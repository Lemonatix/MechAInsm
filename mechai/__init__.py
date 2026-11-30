"""MechAI: lernendes Modell fuer Reaktionsmechanismen auf Ebene einzelner Elektronenpfeile.

Ein Mechanismus ist hier eine Folge von Elektronenbewegungen ("arrow pushing").
Das Modell sieht den aktuellen Zustand als Molekuelgraph (alle H explizit) und
sagt den naechsten Pfeil voraus -- oder STOP. Die Chemie (Bindungsordnungen,
Formalladungen) folgt deterministisch aus dem Pfeil, siehe :mod:`mechai.state`.
"""
