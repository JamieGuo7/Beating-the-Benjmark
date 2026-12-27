"""
v3: one pooled model across stocks, scored against pooled ridge.

    python -m trader.v3.run ridge M-mse     # fit designs on walk-forward
    python -m trader.v3.run --report        # compare every saved design to ridge

The design is frozen in docs/v3-plan.md and `spec.py`. Nothing here runs on import.
"""
