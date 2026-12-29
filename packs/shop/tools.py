"""Example pack: a small online shop. Copy this folder to test your own tools.

Every public function in this file becomes a tool. The docstring and type hints are what the model sees.
The file is loaded again for every run, so changes a tool makes to ORDERS never carry over to the next run.
"""

SYSTEM_PROMPT = "You are a support assistant for an online shop. Use the tools to look up and change orders."

ORDERS = {
    "A17": {"customer": "Priya Shah", "item": "desk lamp", "total": 129.50, "status": "shipped", "arrives": "2026-12-30"},
    "B02": {"customer": "Priya Shah", "item": "coffee mug set", "total": 45.25, "status": "delivered", "arrives": "2026-12-18"},
    "C31": {"customer": "Tom Reed", "item": "office chair", "total": 310.00, "status": "processing", "arrives": "2027-01-06"},
}


def _find(order_id: str) -> dict:  # a leading underscore keeps a helper from becoming a tool
    if order_id not in ORDERS:
        raise ValueError(f"no order {order_id}")
    return ORDERS[order_id]


def get_order(order_id: str) -> dict:
    """Look up one order: customer, item, total in dollars, status and arrival date.

    Args:
        order_id: The order number, e.g. A17
    """
    return _find(order_id)


def find_orders(customer: str) -> list[str]:
    """List the order numbers of one customer.

    Args:
        customer: The customer's full name
    """
    return [number for number, order in ORDERS.items() if order["customer"].lower() == customer.lower()]


def refund_order(order_id: str, amount: float) -> str:
    """Refund an order, in full or in part.

    Args:
        order_id: The order number, e.g. A17
        amount: The amount to refund in dollars
    """
    order = _find(order_id)
    if amount > order["total"]:
        raise ValueError(f"cannot refund {amount}: order {order_id} was only {order['total']}")
    order["status"] = "refunded"
    return f"refunded {amount} dollars for order {order_id}"
