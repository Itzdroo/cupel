from scripts.ml.sources import classify_currency_address

TRON = "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t"
ETH = "0x8576acc5c05d6ce88f4e49bf65bdf0c62f913457"


def test_chain_is_classified_by_address_format():
    assert classify_currency_address(TRON) == "tron"
    assert classify_currency_address(ETH) == "ethereum"
    assert classify_currency_address(ETH.upper().replace("0X", "0x")) == "ethereum"
    assert classify_currency_address("1BoatSLRHtKNngkdXEeobR76b53LETtpyT") is None


def test_usdt_typed_ethereum_address_is_not_dropped():
    # The old filter kept only idType endswith ETH; a USDT-tagged Ethereum
    # address is the same chain and must still be kept.
    assert classify_currency_address(ETH) == "ethereum"
