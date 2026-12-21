"""The claims that ship with the risk model, in one place.

The caveat is the sentence a reader sees next to a ranking, so it is part of the
model rather than a line of copy: it says what the score was fitted on, what it
was tested against, and what it is not. It used to live in two places, a literal
in the trainer and a hand-edited string in the shipped artifact, which meant a
retrain would quietly replace the honest text with a shorter one and nobody
would notice until someone read the API note. Now the trainer writes this
constant and a test checks that the shipped artifact carries it, so a rebuild
either preserves the caveat or fails loudly.

``PROVISIONAL`` is here for the same reason. The model card calls the model
provisional: there is no false-positive measurement, and the precision figure
sits on a sample that was missing its hardest cases. A machine-readable version
of that word that a rebuild silently drops is a claim with an expiry date nobody
wrote down, so the trainer writes this flag too and the same test holds the two
together.
"""

SHIPPED_CAVEAT = (
    "Fitted on 147 scam wallets against 135 ordinary wallets whose activity spread was matched to theirs, "
    "so the score is not a restatement of how busy a wallet is. It has been tested against two sources it "
    "never saw (Etherscan hack-alert tags, the OFAC sanctions list, both Ethereum address lists) and puts "
    "those wallets in its high band about eleven and nine times as often as ordinary wallets, though less "
    "often than its own scam class: evidence that the behaviour carries to Ethereum wallets it has not "
    "seen, rather than confirmation. Ordinary wallets that move value straight through can score like "
    "scam wallets. Read it as a triage ranking, not a probability. The evaluation numbers are upper "
    "bounds: wallets busier than the fetch page cap were dropped, and the busiest wallets dropped were "
    "ordinary, so precision and the AUCs are measured on a sample missing them."
)

PROVISIONAL = True
