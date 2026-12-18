from shop.cart import Cart


def test_total_adds_tax():
    c = Cart("south")
    c.add_item("A1", 2, 500)
    assert c.total_cents() == 1070
