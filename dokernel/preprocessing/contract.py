VERSION = 1

DECIMALS = 1
DDOF = 1
SCALE_FLOOR = 1e-9
DTYPE = "float32"

def describe() -> dict[str, object]:
    """The contract as plain data, as stored next to released weights."""
    return {"decimals": DECIMALS, "ddof": DDOF, "scale_floor": SCALE_FLOOR, "dtype": DTYPE}
