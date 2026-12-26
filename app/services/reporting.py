from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import networkx as nx

from app.services.heuristics import PARTIAL_NOTE
from app.models.schemas import (
    AnalysisProfile,
    AnomalyFinding,
    DecodedTransferEvent,
    ProtocolRoleFinding,
    RankedDispersalCandidate,
    UseCaseReport,
)


def _format_value(value: float) -> str:
    """A token amount as the card prints it: dollars above 100, tokens below."""

    if value <= 0:
        return "nothing"
    if value > 100:
        return f"${value:,.2f}"
    return f"{value:,.4f} tokens"


class UseCaseReportBuilder:
    def build(
        self,
        graph: nx.DiGraph,
        events: list[DecodedTransferEvent],
        anomalies: list[AnomalyFinding],
        *,
        profile: AnalysisProfile,
        root_target: str | None = None,
        partial_wallets: frozenset[str] = frozenset(),
        coverage: Any | None = None,
        ranking_available: bool = True,
    ) -> UseCaseReport:
        # The traced address is an input, not a discovered role. Incident
        # response treats it as the victim, so it is excluded there; the audit
        # and compliance profiles review the root itself, so its labels stand.
        protocol_roles = self.detect_protocol_roles(
            graph,
            events,
            root_target=root_target if profile == "incident_response" else None,
        )
        self.annotate_graph(graph, protocol_roles, anomalies)

        if profile == "defi_audit":
            return self._defi_audit_report(graph, events, anomalies, protocol_roles)
        if profile == "compliance_reporting":
            return self._compliance_report(graph, events, anomalies, protocol_roles)
        return self._incident_response_report(
            graph,
            events,
            anomalies,
            protocol_roles,
            root_target=root_target,
            partial_wallets=partial_wallets,
            coverage=coverage,
            ranking_available=ranking_available,
        )

    def detect_protocol_roles(
        self,
        graph: nx.DiGraph,
        events: list[DecodedTransferEvent],
        *,
        root_target: str | None = None,
    ) -> list[ProtocolRoleFinding]:
        """Classify wallets by structural role.

        ``root_target`` is skipped when the caller passes it; the report builder
        does that for the incident-response profile, where the root is the
        victim rather than a wallet under review.
        """
        tokens_by_node: dict[str, set[str]] = defaultdict(set)
        blocks_by_node: dict[str, set[int]] = defaultdict(set)
        txs_by_node: dict[str, set[str]] = defaultdict(set)

        for event in events:
            for address in (event.from_address, event.to_address):
                tokens_by_node[address].add(event.token_symbol)
                blocks_by_node[address].add(event.block_number)
                txs_by_node[address].add(event.tx_hash)

        roles: list[ProtocolRoleFinding] = []
        root_key = root_target.lower() if root_target else None
        for node in graph.nodes:
            if root_key is not None and str(node).lower() == root_key:
                continue
            in_degree = graph.in_degree(node)
            out_degree = graph.out_degree(node)
            total_in = float(graph.nodes[node].get("total_in", 0.0))
            total_out = float(graph.nodes[node].get("total_out", 0.0))
            token_count = len(tokens_by_node.get(node, set()))
            tx_count = len(txs_by_node.get(node, set()))
            balance_ratio = min(total_in, total_out) / max(total_in, total_out) if max(total_in, total_out) else 0.0
            unique_counterparties = len(set(graph.predecessors(node))) + len(set(graph.successors(node)))

            if in_degree >= 2 and out_degree >= 2 and token_count >= 2 and balance_ratio >= 0.2:
                roles.append(
                    ProtocolRoleFinding(
                        address=node,
                        role="liquidity_pool_candidate",
                        confidence=min(0.95, 0.45 + (token_count * 0.08) + (balance_ratio * 0.25)),
                        evidence={
                            "in_degree": in_degree,
                            "out_degree": out_degree,
                            "token_count": token_count,
                            "balance_ratio": round(balance_ratio, 4),
                            "tx_count": tx_count,
                        },
                    )
                )
            if in_degree >= 4 and out_degree >= 4 and unique_counterparties >= 8 and balance_ratio >= 0.4:
                roles.append(
                    ProtocolRoleFinding(
                        address=node,
                        role="exchange_candidate",
                        confidence=min(0.96, 0.5 + (unique_counterparties * 0.03) + (balance_ratio * 0.2)),
                        evidence={
                            "in_degree": in_degree,
                            "out_degree": out_degree,
                            "unique_counterparties": unique_counterparties,
                            "balance_ratio": round(balance_ratio, 4),
                            "tx_count": tx_count,
                        },
                    )
                )
            if in_degree >= 4 and out_degree >= 4 and unique_counterparties >= 6 and balance_ratio >= 0.5:
                roles.append(
                    ProtocolRoleFinding(
                        address=node,
                        role="bridge_candidate",
                        confidence=min(0.93, 0.48 + (unique_counterparties * 0.03) + (balance_ratio * 0.18)),
                        evidence={
                            "in_degree": in_degree,
                            "out_degree": out_degree,
                            "unique_counterparties": unique_counterparties,
                            "balance_ratio": round(balance_ratio, 4),
                            "tx_count": tx_count,
                        },
                    )
                )
            elif out_degree >= 4 and token_count >= 2:
                roles.append(
                    ProtocolRoleFinding(
                        address=node,
                        role="swap_router_candidate",
                        confidence=min(0.9, 0.4 + (out_degree * 0.05) + (token_count * 0.08)),
                        evidence={
                            "out_degree": out_degree,
                            "token_count": token_count,
                            "block_count": len(blocks_by_node.get(node, set())),
                            "tx_count": tx_count,
                        },
                    )
                )

            if out_degree > 5:
                roles.append(
                    ProtocolRoleFinding(
                        address=node,
                        role="dispersal_hub",
                        confidence=min(0.95, 0.5 + (out_degree * 0.04)),
                        evidence={"out_degree": out_degree, "total_out": total_out, "tx_count": tx_count},
                    )
                )
            if in_degree > 5 and total_out < total_in * 0.25:
                roles.append(
                    ProtocolRoleFinding(
                        address=node,
                        role="collector_wallet",
                        confidence=min(0.92, 0.45 + (in_degree * 0.04)),
                        evidence={"in_degree": in_degree, "total_in": total_in, "total_out": total_out},
                    )
                )
        # One role per wallet. A wallet can clear two structural tests at once
        # (a hub that also collects), and the graph already collapses them to
        # one; listing both in the report printed the same address twice with
        # two different labels and two different sets of evidence, which reads
        # as a contradiction rather than as two readings of one wallet. The
        # highest-confidence role is the one the graph shows, so the list keeps
        # that one and drops the other.
        best_by_address: dict[str, ProtocolRoleFinding] = {}
        for role in roles:
            key = role.address.lower()
            current = best_by_address.get(key)
            if current is None or role.confidence > current.confidence:
                best_by_address[key] = role
        return sorted(best_by_address.values(), key=lambda item: item.confidence, reverse=True)[:20]

    def annotate_graph(
        self,
        graph: nx.DiGraph,
        roles: list[ProtocolRoleFinding],
        anomalies: list[AnomalyFinding],
    ) -> None:
        role_by_address = {role.address: role for role in roles}
        anomaly_nodes = {finding.node for finding in anomalies if finding.node}
        anomaly_path_nodes = {address for finding in anomalies for address in finding.path}
        for node in graph.nodes:
            tags: list[str] = []
            risk_score = 0.0
            role = role_by_address.get(node)
            if role:
                tags.append(role.role)
                risk_score = max(risk_score, role.confidence)
            if node in anomaly_nodes or node in anomaly_path_nodes:
                tags.append("anomaly_path")
                risk_score = max(risk_score, 0.85)
            graph.nodes[node]["role"] = role.role if role else None
            graph.nodes[node]["tags"] = sorted(set(tags))
            graph.nodes[node]["risk_score"] = round(min(1.0, risk_score), 4)

    # -- recommended actions ------------------------------------------------
    # Actions are written from what the case actually holds. A fixed list tells
    # an investigator to escalate findings that were never raised and to check
    # touchpoints that do not exist, which reads as boilerplate on a thin case
    # and, worse, implies work the case does not support.
    def _incident_actions(
        self,
        *,
        anomalies: list[AnomalyFinding],
        exchange_roles: list[ProtocolRoleFinding],
        bridge_roles: list[ProtocolRoleFinding],
        ranked_candidates: list[RankedDispersalCandidate],
        events: list[DecodedTransferEvent],
        coverage: Any | None = None,
        ranking_available: bool = True,
    ) -> list[str]:
        if not events:
            return [
                "No transfer was decoded for this window: check the address, the block range and the token filter before reporting anything.",
            ]
        high = [finding for finding in anomalies if finding.severity == "high"]
        medium = [finding for finding in anomalies if finding.severity == "medium"]
        actions: list[str] = []
        if high:
            actions.append(
                f"Prioritise the {len(high)} high-severity path(s) for exchange or bridge notification."
            )
        elif medium:
            actions.append(
                f"No high-severity finding fired. Review the {len(medium)} medium-severity finding(s) before treating this window as clean."
            )
        elif anomalies:
            actions.append(
                f"Only {len(anomalies)} low-severity finding(s) fired. Widen the block range before treating this wallet as low risk."
            )
        else:
            actions.append(
                "No rule finding fired on this window. That is not evidence of ordinary behaviour: widen the block range before drawing a conclusion."
            )
        gap = self._coverage_gap(coverage)
        if exchange_roles and gap:
            # A freeze request is the one action here that leaves the tool and
            # reaches a third party, so it cannot be written with the same
            # confidence on a trace that stopped short of the wallets behind it.
            actions.append(
                f"{len(exchange_roles)} exchange candidate wallet(s) receive or send the suspicious chain, but the trace is "
                f"partial: {gap}. Re-run on the exact wallets before drafting a freeze request, and treat any draft as a "
                "starting point rather than a filing."
            )
        elif exchange_roles:
            actions.append(
                f"Escalate the {len(exchange_roles)} exchange candidate wallet(s) that receive or send the suspicious chain, and draft the freeze request from that touchpoint."
            )
        else:
            actions.append(
                "No exchange candidate appeared in this window, so no freeze request can be drafted from it."
            )
        if bridge_roles:
            actions.append(
                f"Inspect the {len(bridge_roles)} bridge candidate wallet(s) for a cross-chain exit."
            )
        if ranked_candidates:
            # The list this counts is value order, and calling it a ranking sent
            # a reader to the largest transfer instead of the highest-risk
            # wallet: on the documented case those are different addresses. The
            # pointer goes to the risk ranking, which is a different list.
            top_up_count = sum(1 for candidate in ranked_candidates if candidate.top_up)
            top_up_str = ""
            if top_up_count:
                # What the added rows are is on each row: some passed the value
                # on and some are holding it. A sentence above the list that
                # picked one of those answers contradicted the rows underneath.
                top_up_str = (
                    f" {top_up_count} of them were added because too few wallets were flagged in this window. "
                    "They are not findings: each one says on the row whether the wallet passed the value on "
                    "or is holding it."
                )
            # Where to start reading is only a ranking when one was produced. On
            # a chain the model does not rank, the pointer goes to what the case
            # does carry rather than to a list the reader will not find.
            pointer = (
                "Read the risk ranking first: value order and risk order answer different questions, and the wallet "
                "to open first is the top of the risk ranking, not the top of this list."
                if ranking_available
                else "On this chain the report ranks nothing, so read the rule findings and the exit hop."
            )
            actions.append(
                f"{len(ranked_candidates)} dispersal candidate(s) are listed in value order, largest transfer first."
                f"{top_up_str} {pointer}"
            )
        actions.append("Export the report payload before widening the block range.")
        actions.append(
            "Increase max depth only after confirming the root address and the initial dispersal path."
        )
        return actions

    @staticmethod
    def _coverage_gap(coverage: Any | None) -> str:
        """What the fetch did not reach, in words, or "" when it reached everything.

        The report's confidence has to match the trace behind it. Both gaps are
        named with their numbers so the reader can judge the claim rather than
        take it: wallets that were seen and never fetched, and wallets whose
        transfer list was cut before it ended.
        """

        if coverage is None:
            return ""
        discovered = int(getattr(coverage, "wallets_discovered", 0) or 0)
        not_queried = int(getattr(coverage, "wallets_not_queried", 0) or 0)
        truncated = list(getattr(coverage, "truncated", []) or [])
        parts: list[str] = []
        if not_queried:
            parts.append(
                f"{not_queried} of {discovered} wallet(s) were seen but never fetched"
                if discovered
                else f"{not_queried} wallet(s) were seen but never fetched"
            )
        if truncated:
            parts.append(f"{len(truncated)} wallet(s) had their transfer list cut short")
        return "; ".join(parts)

    def _defi_actions(
        self,
        *,
        defi_roles: list[ProtocolRoleFinding],
        exchange_roles: list[ProtocolRoleFinding],
        bridge_roles: list[ProtocolRoleFinding],
        anomalies: list[AnomalyFinding],
        events: list[DecodedTransferEvent],
    ) -> list[str]:
        if not events:
            return [
                "No transfer was decoded for this window: check the address, the block range and the token filter before auditing anything.",
            ]
        pools = [role for role in defi_roles if role.role == "liquidity_pool_candidate"]
        routers = [role for role in defi_roles if role.role == "swap_router_candidate"]
        actions: list[str] = []
        if pools:
            actions.append(
                f"Review the {len(pools)} liquidity pool candidate(s) for abnormal reserve movement."
            )
        if routers:
            actions.append(
                f"Compare the {len(routers)} router candidate(s) against known protocol deployments before sign-off."
            )
        if not pools and not routers:
            actions.append(
                "No router or pool candidate met the structural test in this window. Widen the range before concluding the protocol behaved normally."
            )
        if exchange_roles:
            actions.append(
                f"Check the {len(exchange_roles)} exchange candidate wallet(s) for custodial entry or exit points."
            )
        if bridge_roles:
            actions.append(
                f"Escalate the {len(bridge_roles)} bridge candidate wallet(s) for cross-chain validation."
            )
        if anomalies:
            actions.append(
                f"Inspect the {len(anomalies)} anomaly finding(s) that overlap protocol candidates."
            )
        else:
            actions.append(
                "No anomaly finding overlapped a protocol candidate in this window."
            )
        return actions

    def _compliance_actions(
        self,
        *,
        anomalies: list[AnomalyFinding],
        exchange_roles: list[ProtocolRoleFinding],
        bridge_roles: list[ProtocolRoleFinding],
        events: list[DecodedTransferEvent],
    ) -> list[str]:
        if not events:
            return [
                "No transfer was decoded for this window: check the address, the block range and the token filter before filing anything.",
            ]
        actions = [
            "Attach the exported JSON report to the case file with the RPC provider and block range.",
            "Preserve transaction hashes and graph payload as reproducible evidence references.",
        ]
        if anomalies:
            actions.append(
                f"Review the {len(anomalies)} heuristic finding(s) before relying on the report for a regulatory submission."
            )
        else:
            actions.append(
                "No heuristic finding fired on this window; record that the evidence set is transfer records only."
            )
        if exchange_roles:
            actions.append(
                f"Flag the {len(exchange_roles)} exchange candidate wallet(s) as compliance touchpoints in the case notes."
            )
        if bridge_roles:
            actions.append(
                f"Flag the {len(bridge_roles)} bridge candidate wallet(s) as cross-chain compliance touchpoints."
            )
        return actions

    def _defi_audit_report(
        self,
        graph: nx.DiGraph,
        events: list[DecodedTransferEvent],
        anomalies: list[AnomalyFinding],
        roles: list[ProtocolRoleFinding],
    ) -> UseCaseReport:
        defi_roles = [role for role in roles if role.role in {"swap_router_candidate", "liquidity_pool_candidate"}]
        exchange_roles = [role for role in roles if role.role == "exchange_candidate"]
        token_counter = Counter(event.token_symbol for event in events)
        narrative = self._reconstruction_narrative(graph, events, anomalies, "contract behavior around router and pool activity")
        highlights = [
            f"{len(defi_roles)} protocol role candidates detected across {len(token_counter)} token symbols.",
            f"{graph.number_of_edges()} directed transfer links compiled for router/pool flow review.",
            narrative,
        ]
        if exchange_roles:
            highlights.append(f"{len(exchange_roles)} exchange candidate wallets flagged for verification.")
        bridge_roles = [role for role in roles if role.role == "bridge_candidate"]
        if bridge_roles:
            highlights.append(f"{len(bridge_roles)} bridge candidate touchpoints detected for cross-chain review.")
        if anomalies:
            highlights.append(f"{len(anomalies)} findings overlap the transfer graph.")
        return UseCaseReport(
            profile="defi_audit",
            title="DeFi Protocol Auditing",
            summary="Trace fund flows through complex swap routers and liquidity pools to explain contract behavior, not just wallet movement.",
            key_metrics={
                "protocol_candidate_count": len(defi_roles),
                "token_symbol_count": len(token_counter),
                "transfer_count": len(events),
                "graph_density": round(nx.density(graph), 6) if graph.number_of_nodes() > 1 else 0.0,
            },
            highlights=highlights,
            recommended_actions=self._defi_actions(
                defi_roles=defi_roles,
                exchange_roles=exchange_roles,
                bridge_roles=bridge_roles,
                anomalies=anomalies,
                events=events,
            ),
            protocol_roles=defi_roles + exchange_roles + bridge_roles,
        )

    def _incident_response_report(
        self,
        graph: nx.DiGraph,
        events: list[DecodedTransferEvent],
        anomalies: list[AnomalyFinding],
        roles: list[ProtocolRoleFinding],
        *,
        root_target: str | None = None,
        partial_wallets: frozenset[str] = frozenset(),
        coverage: Any | None = None,
        ranking_available: bool = True,
    ) -> UseCaseReport:
        dispersal_roles = [role for role in roles if role.role in {"dispersal_hub", "collector_wallet"}]
        exchange_roles = [role for role in roles if role.role == "exchange_candidate"]
        bridge_roles = [role for role in roles if role.role == "bridge_candidate"]
        ranked_candidates = self._rank_dispersal_candidates(
            graph, events, roles, anomalies, root_target=root_target, partial_wallets=partial_wallets
        )
        candidate_count = len(ranked_candidates) if ranked_candidates else len(dispersal_roles)
        blocks = [event.block_number for event in events]
        unique_recipients = {event.to_address for event in events}
        high_findings = [finding for finding in anomalies if finding.severity == "high"]
        narrative = self._reconstruction_narrative(graph, events, anomalies, "exploit dispersal from the suspicious root wallet")
        highlights = [
            f"{len(unique_recipients)} unique recipient addresses observed.",
            f"{len(high_findings)} high-severity findings identified for escalation.",
            narrative,
        ]
        if blocks:
            first_block, last_block = min(blocks), max(blocks)
            highlights.append(
                f"Activity confined to block {first_block}."
                if first_block == last_block
                else f"Transfer activity spans blocks {first_block} through {last_block}."
            )
        if exchange_roles:
            highlights.append(f"{len(exchange_roles)} exchange candidate wallets detected in the response path.")
        if bridge_roles:
            highlights.append(f"{len(bridge_roles)} bridge candidate wallets detected in the response path.")
        return UseCaseReport(
            profile="incident_response",
            title="Incident Response",
            summary="Rapidly reconstruct exploit dispersal post-incident so investigators can map the fraudulent wallet, follow the money, and act faster.",
            key_metrics={
                "recipient_count": len(unique_recipients),
                "high_severity_findings": len(high_findings),
                "dispersal_candidate_count": candidate_count,
                "first_block": min(blocks) if blocks else None,
                "last_block": max(blocks) if blocks else None,
            },
            highlights=highlights,
            recommended_actions=self._incident_actions(
                anomalies=anomalies,
                exchange_roles=exchange_roles,
                bridge_roles=bridge_roles,
                ranked_candidates=ranked_candidates,
                events=events,
                coverage=coverage,
                ranking_available=ranking_available,
            ),
            protocol_roles=dispersal_roles + exchange_roles + bridge_roles,
            ranked_dispersal_candidates=ranked_candidates,
            report_version="1.1.0",
        )

    def _compliance_report(
        self,
        graph: nx.DiGraph,
        events: list[DecodedTransferEvent],
        anomalies: list[AnomalyFinding],
        roles: list[ProtocolRoleFinding],
    ) -> UseCaseReport:
        total_value = sum(event.amount for event in events)
        token_counter = Counter(event.token_symbol for event in events)
        tx_hashes = {event.tx_hash for event in events}
        exchange_roles = [role for role in roles if role.role == "exchange_candidate"]
        bridge_roles = [role for role in roles if role.role == "bridge_candidate"]
        narrative = self._reconstruction_narrative(graph, events, anomalies, "evidence trail for compliance review")
        highlights = [
            f"{len(events)} decoded ERC-20 transfer events retained in the evidence set.",
            f"{len(tx_hashes)} unique transactions represented in the visual report.",
            f"{len(anomalies)} heuristic findings included for audit review.",
            narrative,
        ]
        if exchange_roles:
            highlights.append(f"{len(exchange_roles)} exchange candidate wallets were flagged in the evidence set.")
        if bridge_roles:
            highlights.append(f"{len(bridge_roles)} bridge candidate wallets were flagged in the evidence set.")
        return UseCaseReport(
            profile="compliance_reporting",
            title="Compliance Reporting",
            summary="Generate transparent, visual evidence reports that reconstruct what happened and preserve the transaction trail for review.",
            key_metrics={
                "decoded_transfer_count": len(events),
                "unique_transaction_count": len(tx_hashes),
                "unique_token_count": len(token_counter),
                "aggregate_display_value": round(total_value, 8),
                "graph_node_count": graph.number_of_nodes(),
                "graph_link_count": graph.number_of_edges(),
            },
            highlights=highlights,
            recommended_actions=self._compliance_actions(
                anomalies=anomalies,
                exchange_roles=exchange_roles,
                bridge_roles=bridge_roles,
                events=events,
            ),
            protocol_roles=roles,
        )

    def _reconstruction_narrative(
        self,
        graph: nx.DiGraph,
        events: list[DecodedTransferEvent],
        anomalies: list[AnomalyFinding],
        focus: str,
    ) -> str:
        if not events:
            return f"No transfer trail was retained for {focus}."

        first_block = min(event.block_number for event in events)
        last_block = max(event.block_number for event in events)
        window = (
            f"within block {first_block}"
            if first_block == last_block
            else f"from block {first_block} to {last_block}"
        )
        suspicious_nodes = {finding.node for finding in anomalies if finding.node}
        if suspicious_nodes:
            primary = sorted(suspicious_nodes)[0]
            return (
                f"Reconstructed {focus} {window}, "
                f"anchoring the trail around {primary} and the surrounding anomaly path."
            )
        root = max(
            graph.nodes,
            key=lambda node: float(graph.nodes[node].get("risk_score", 0.0)) if node in graph else 0.0,
            default=None,
        )
        if root:
            return f"Reconstructed {focus} from block {first_block} to {last_block} around {root}."
        return f"Reconstructed {focus} from block {first_block} to {last_block}."

    def _rank_dispersal_candidates(
        self,
        graph: nx.DiGraph,
        events: list[DecodedTransferEvent],
        roles: list[ProtocolRoleFinding],
        anomalies: list[AnomalyFinding],
        *,
        root_target: str | None = None,
        partial_wallets: frozenset[str] = frozenset(),
    ) -> list[RankedDispersalCandidate]:
        if not events or not graph.nodes:
            return []

        exchange_addresses = {r.address.lower() for r in roles if r.role in {"exchange_candidate", "bridge_candidate"}}
        wallet_nodes = [n for n, data in graph.nodes(data=True) if data.get("kind") != "transaction"]

        if not wallet_nodes:
            return []

        # The root is the address the caller asked about, not the sender of the
        # first decoded event. When the traced wallet is the recipient of the
        # first transfer, which is the ordinary shape of a scam case, the two
        # differ: that sender is the counterparty, and ranking from it put the
        # traced wallet in its own dispersal list and measured every hop from
        # the wrong node.
        root_address = (root_target or events[0].from_address).lower()
        root_node_in_graph = next((w for w in wallet_nodes if w.lower() == root_address), None)
        if root_node_in_graph is None:
            root_node_in_graph = wallet_nodes[0]
            root_address = root_node_in_graph.lower()

        undirected_g = graph.to_undirected()
        hop_distances: dict[str, int] = {}

        for w in wallet_nodes:
            w_lower = w.lower()
            try:
                if root_node_in_graph in undirected_g and w in undirected_g:
                    dist = nx.shortest_path_length(undirected_g, source=root_node_in_graph, target=w)
                    hop_distances[w_lower] = max(1, int(dist))
                else:
                    hop_distances[w_lower] = 2
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                hop_distances[w_lower] = 3

        wallet_values: dict[str, float] = {}
        for w in wallet_nodes:
            data = graph.nodes[w]
            val = float(data.get("total_in", 0.0)) + float(data.get("total_out", 0.0))
            wallet_values[w.lower()] = val

        max_val = max(wallet_values.values()) if wallet_values and max(wallet_values.values()) > 0 else 1.0

        candidate_pool: set[str] = set()
        for r in roles:
            candidate_pool.add(r.address)
        for a in anomalies:
            if a.node:
                candidate_pool.add(a.node)
            for p in a.path:
                candidate_pool.add(p)

        # Filter before counting. The old order counted whatever the findings
        # carried, then dropped anything that was not a wallet, so a finding
        # holding transaction hashes could make a pool of three real addresses
        # look full and switch the top-up off.
        candidate_pool = {w for w in candidate_pool if w.lower() != root_address and w in graph.nodes}

        # Top-up, and only with wallets that moved value in this window. A node
        # that received and sent nothing is not a place the money went, and
        # filling the list with the largest of those presented a dead end as a
        # dispersal: the row claimed an amount was routed in N hops by a wallet
        # that routed nothing. Rows added here also say whether the wallet
        # passed the value on or is holding it, because those are two different
        # answers to "where did it go".
        top_up: set[str] = set()
        if len(candidate_pool) < 5:
            placeable = [
                w
                for w in wallet_nodes
                if w.lower() != root_address
                and w not in candidate_pool
                and wallet_values.get(w.lower(), 0.0) > 0
            ]
            placeable.sort(key=lambda w: wallet_values.get(w.lower(), 0.0), reverse=True)
            for w in placeable:
                if len(candidate_pool) + len(top_up) >= 5:
                    break
                top_up.add(w)
            candidate_pool |= top_up

        scored_candidates = []
        for w in candidate_pool:
            w_lower = w.lower()
            val = wallet_values.get(w_lower, 0.0)
            val_score = min(1.0, val / max_val) if max_val > 0 else 0.0
            hops = hop_distances.get(w_lower, 2)
            hop_score = max(0.1, 1.0 - 0.25 * (hops - 1))
            is_ex = w_lower in exchange_addresses

            ex_bonus = 0.35 if is_ex else 0.0
            composite_score = round(min(0.99, (val_score * 0.4) + (hop_score * 0.35) + ex_bonus), 2)

            # The number on the card is this wallet's inflow plus its outflow in
            # the window, so the line says received and sent rather than
            # "routed": one word covered both directions and overstated what a
            # wallet that kept most of what arrived actually passed on.
            total_in = float(graph.nodes[w].get("total_in", 0.0))
            total_out = float(graph.nodes[w].get("total_out", 0.0))
            movement = f"{_format_value(total_in)} received, {_format_value(total_out)} sent on"
            hop_str = f"{hops} hop{'s' if hops > 1 else ''}"
            ex_str = "; flagged as Exchange/Bridge Touchpoint" if is_ex else ""
            if w in top_up:
                if total_out > 0:
                    why = (
                        "No rule flagged this wallet: it is listed because the case had too few flagged "
                        "wallets to show where the value went."
                    )
                else:
                    why = (
                        "It received this from the traced wallet and sent nothing on in this window, so it is "
                        "a holding place rather than a hand-off; no rule flagged it."
                    )
                justification_detail = f"{movement} in {hop_str}{ex_str}. {why}"

            else:
                justification_detail = f"{movement} in {hop_str}{ex_str}"

            is_partial = w_lower in partial_wallets
            scored_candidates.append({
                "address": w,
                "score": composite_score,
                "total_value": val,
                "hops": hops,
                "is_exchange": is_ex,
                "justification_detail": justification_detail,
                "partial": is_partial,
                "partial_note": PARTIAL_NOTE if is_partial else None,
                "top_up": w in top_up,
            })

        # Value order, not risk order. This card sits next to the model's
        # ranking, which is the list that ranks suspects; a second score printed
        # beside it invited the reader to compare two different scales. The
        # composite score stays in the payload for anything that reads it, but
        # the list a person sees is the structural one: who received the value.
        scored_candidates.sort(key=lambda x: (x["total_value"], x["score"], -x["hops"]), reverse=True)

        results: list[RankedDispersalCandidate] = []
        for idx, c in enumerate(scored_candidates[:15], start=1):
            rank_justification = c["justification_detail"]
            results.append(
                RankedDispersalCandidate(
                    address=c["address"],
                    rank=idx,
                    score=c["score"],
                    total_value=c["total_value"],
                    hops=c["hops"],
                    is_exchange=c["is_exchange"],
                    justification=rank_justification,
                    partial=c["partial"],
                    partial_note=c["partial_note"],
                    top_up=c["top_up"],
                )
            )

        return results
