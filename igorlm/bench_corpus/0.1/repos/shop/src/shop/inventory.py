"""Stock lookups."""


def stock_level(db, sku):
    return db.query("select qty from stock where sku = ?", sku)


def restock_window(days):
    return list(range(1, days))
