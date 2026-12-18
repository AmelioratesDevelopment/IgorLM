"""Sales tax per region."""
TAX_RATES = {"south": 0.07, "east": 0.05}


def tax_for(region, net_cents):
    return int(net_cents * TAX_RATES.get(region, 0.0))
