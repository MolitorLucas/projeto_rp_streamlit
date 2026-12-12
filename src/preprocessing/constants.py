"""Domain constants and validation vocabularies for CS:GO datasets."""

VALID_MAPS: tuple[str, ...] = (
    "Mirage",
    "Inferno",
    "Train",
    "Overpass",
    "Cache",
    "Nuke",
    "Dust2",
    "Cobblestone",
    "Vertigo",
)

VALID_BEST_OF: tuple[int, ...] = (1, 2, 3, 5)

INVALID_ENTITY_TOKENS: tuple[str, ...] = (
    "",
    "0",
    "0.0",
    "default",
    "tba",
    "unknown",
    "-",
    "nan",
    "none",
    "null",
    "n/a",
)

PICKS_BAN_T1_COLS: tuple[str, ...] = ("t1_removed_1", "t1_removed_2", "t1_removed_3")
PICKS_BAN_T2_COLS: tuple[str, ...] = ("t2_removed_1", "t2_removed_2", "t2_removed_3")
PICKS_BAN_COLS: tuple[str, ...] = PICKS_BAN_T1_COLS + PICKS_BAN_T2_COLS
PICKS_PICK_COLS: tuple[str, ...] = ("t1_picked_1", "t2_picked_1")
PICKS_VETO_COLS: tuple[str, ...] = PICKS_BAN_COLS + PICKS_PICK_COLS + ("left_over",)

ECONOMY_ROUNDS: tuple[int, ...] = tuple(range(1, 31))
ECONOMY_T1_COLS: tuple[str, ...] = tuple(f"{r}_t1" for r in ECONOMY_ROUNDS)
ECONOMY_T2_COLS: tuple[str, ...] = tuple(f"{r}_t2" for r in ECONOMY_ROUNDS)
ECONOMY_WINNER_COLS: tuple[str, ...] = tuple(f"{r}_winner" for r in ECONOMY_ROUNDS)

DEFAULT_PISTOL_EQUIPMENT: float = 4250.0
MAX_TEAM_EQUIPMENT: float = 38000.0

BUY_TIER_BINS: tuple[float, ...] = (-1.0, 5000.0, 10000.0, 20000.0, float("inf"))
BUY_TIER_LABELS: tuple[str, ...] = ("eco", "semi_eco", "force_buy", "full_buy")
