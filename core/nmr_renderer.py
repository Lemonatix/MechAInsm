"""
Simulation und Darstellung von 1H- und 13C-NMR-Spektren mit Plotly.

Die Signale werden als Summe lorentzfoermiger Linien aufgebaut. Multipletts
entstehen dabei aus den tatsaechlichen Kopplungskonstanten der Daten (Regeln
erster Ordnung) und nicht aus einer festen Aufspaltung -- ein als "dd"
deklariertes Signal mit J = 10.1, 3.4 Hz wird also auch als vier Linien mit
genau diesen Abstaenden gezeichnet.
"""

import math
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go


class NMRRenderer:
    #: Spektrometerfrequenz; legt die Umrechnung Hz <-> ppm fest
    SPECTROMETER_MHZ = 400.0

    #: Halbwertsbreite der Einzellinie in Hz. Reale 1H-Linien liegen bei
    #: 0.5-1 Hz. Der frueher verwendete Wert entsprach 6 Hz und war damit
    #: breiter als eine typische Kopplung -- jede Aufspaltung verschwand darin.
    LINEWIDTH_HZ_1H = 1.2
    #: Unaufgeloeste Multipletts ("m") werden bewusst breiter gezeichnet
    LINEWIDTH_HZ_MULTIPLET = 9.0
    LINEWIDTH_PPM_13C = 0.12

    #: Punktzahl des Rasters. Muss zur Linienbreite passen: bei 1.2 Hz
    #: Halbwertsbreite braucht es rund 0.25 Hz Abstand, damit die Linie
    #: glatt gezeichnet wird statt zu flimmern.
    SAMPLES_1H = 20000
    SAMPLES_13C = 16000

    RANGE_1H = (-0.5, 11.0)
    RANGE_13C = (-10.0, 220.0)

    DEFAULT_J_HZ = 7.0

    #: Wie viele Kopplungspartner eine Multiplizitaet bedeutet
    MULTIPLICITY_SPLITS = {
        "s": 0, "br s": 0, "brs": 0, "bs": 0,
        "d": 1,
        "t": 2,
        "q": 3,
        "quint": 4, "p": 4, "pent": 4,
        "sext": 5,
        "sept": 6, "hept": 6,
        "dd": 2, "ddd": 3, "dddd": 4,
        "dt": 3, "td": 3, "dq": 4, "qd": 4,
    }

    # -------------------------------------------------------------- Helpers

    @classmethod
    def _lorentzian(cls, x: np.ndarray, x0: float, area: float, fwhm: float) -> np.ndarray:
        """Lorentzprofil mit Flaeche ``area`` und Halbwertsbreite ``fwhm``."""
        half = fwhm / 2.0
        return (area / math.pi) * half / ((x - x0) ** 2 + half ** 2)

    @staticmethod
    def _parse_couplings(coupling: str) -> List[float]:
        """Zieht die J-Werte aus einem String wie ``J = 10.1, 3.4 Hz``."""
        if not coupling:
            return []
        return [float(value) for value in re.findall(r"\d+(?:\.\d+)?", coupling)]

    @classmethod
    def _multiplet_lines(cls, multiplicity: str, couplings: Sequence[float]
                         ) -> List[Tuple[float, float]]:
        """Linien eines Multipletts erster Ordnung als (Versatz in Hz, Gewicht).

        Jede Kopplung spaltet jede vorhandene Linie in zwei Haelften auf. Zwei
        gleiche J ergeben so automatisch ein 1:2:1-Triplett, zwei verschiedene
        die vier Linien eines dd.
        """
        key = (multiplicity or "s").strip().lower()
        splits = cls.MULTIPLICITY_SPLITS.get(key)
        if splits is None:
            return []  # unbekannt oder "m": unaufgeloest

        values = list(couplings)
        if not values:
            values = [cls.DEFAULT_J_HZ]
        # Fehlende J-Werte mit dem letzten bekannten auffuellen
        while len(values) < splits:
            values.append(values[-1])
        values = values[:splits]

        lines: List[Tuple[float, float]] = [(0.0, 1.0)]
        for j in values:
            split: List[Tuple[float, float]] = []
            for offset, weight in lines:
                split.append((offset - j / 2.0, weight / 2.0))
                split.append((offset + j / 2.0, weight / 2.0))
            lines = split
        return lines

    @classmethod
    def _theme(cls, dark_mode: bool) -> Dict[str, str]:
        return {
            "bg": "#030508" if dark_mode else "#ffffff",
            "grid": "rgba(255,255,255,0.05)" if dark_mode else "rgba(0,0,0,0.05)",
            "text": "#94a3b8" if dark_mode else "#475569",
            "title": "#f8fafc" if dark_mode else "#0f172a",
            "label_bg": "rgba(15,23,42,0.85)" if dark_mode else "rgba(255,255,255,0.88)",
        }

    @staticmethod
    def _annotation_offsets(shifts: Sequence[float], span: float) -> List[int]:
        """Staffelt die Beschriftungen, damit dicht benachbarte Signale sich
        nicht ueberdecken (13C-Methylgruppen liegen oft 0.1 ppm auseinander)."""
        order = sorted(range(len(shifts)), key=lambda i: shifts[i])
        offsets = [0] * len(shifts)
        min_gap = span * 0.045
        level, previous = 0, None
        for index in order:
            if previous is not None and abs(shifts[index] - previous) < min_gap:
                level = (level + 1) % 3
            else:
                level = 0
            offsets[index] = level
            previous = shifts[index]
        return offsets

    @classmethod
    def _peak_height(cls, x: np.ndarray, y: np.ndarray, shift: float,
                     window: float) -> float:
        """Tatsaechliche Kurvenhoehe am Signal.

        Frueher wurde hier die Hoehe einer gedachten Einzellinie berechnet.
        Bei aufgespaltenen oder verbreiterten Signalen lag die Beschriftung
        dadurch bis zum Dreifachen ueber der gezeichneten Kurve.
        """
        mask = (x >= shift - window) & (x <= shift + window)
        if not mask.any():
            return 0.0
        return float(y[mask].max())

    # ---------------------------------------------------------------- 1H

    @classmethod
    def render_1h_spectrum(cls, peaks: List[Dict[str, Any]], dark_mode: bool = True) -> go.Figure:
        low, high = cls.RANGE_1H
        x = np.linspace(low, high, cls.SAMPLES_1H)
        y = np.zeros_like(x)

        to_ppm = 1.0 / cls.SPECTROMETER_MHZ
        line_ppm = cls.LINEWIDTH_HZ_1H * to_ppm
        multiplet_ppm = cls.LINEWIDTH_HZ_MULTIPLET * to_ppm

        for peak in peaks:
            shift = float(peak.get("shift", 1.0))
            integration = float(peak.get("integration", 1) or 1)
            multiplicity = peak.get("multiplicity", "s")
            couplings = cls._parse_couplings(peak.get("coupling", ""))

            lines = cls._multiplet_lines(multiplicity, couplings)
            if not lines:
                # "m": als ein verbreitertes Signal darstellen
                y += cls._lorentzian(x, shift, integration, multiplet_ppm)
                continue

            for offset_hz, weight in lines:
                y += cls._lorentzian(x, shift + offset_hz * to_ppm,
                                     integration * weight, line_ppm)

        theme = cls._theme(dark_mode)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines",
            line=dict(color="#ef4444" if dark_mode else "#be123c", width=1.6),
            name="1H",
            hovertemplate="δ %{x:.3f} ppm<extra></extra>",
        ))

        span = high - low
        shifts = [float(p.get("shift", 1.0)) for p in peaks]
        levels = cls._annotation_offsets(shifts, span)
        peak_max = float(y.max()) if len(y) else 1.0

        for peak, shift, level in zip(peaks, shifts, levels):
            integration = peak.get("integration", 1)
            multiplicity = peak.get("multiplicity", "s")
            height = cls._peak_height(x, y, shift, window=max(0.06, multiplet_ppm * 3))
            fig.add_annotation(
                x=shift, y=height,
                text=f"{peak.get('assignment', '')}<br>{integration}H, {multiplicity}",
                showarrow=True, arrowhead=1, arrowsize=0.8,
                arrowcolor=theme["text"], ax=0, ay=-28 - level * 26,
                font=dict(color=theme["title"], size=9),
                bgcolor=theme["label_bg"], bordercolor="#ef4444", borderwidth=1,
            )

        fig.update_layout(
            title=dict(
                text=f"Simuliertes 1H-NMR ({cls.SPECTROMETER_MHZ:.0f} MHz, CDCl3)",
                font=dict(family="Outfit, sans-serif", size=16, color=theme["title"]),
            ),
            xaxis=dict(
                title="Chemische Verschiebung δ (ppm)",
                # Nur range setzen: zusammen mit autorange="reversed" waren
                # frueher zwei widerspruechliche Angaben aktiv.
                range=[high, low],
                gridcolor=theme["grid"], color=theme["text"], zeroline=False,
            ),
            yaxis=dict(
                title="Intensität (willkürliche Einheiten)",
                range=[-peak_max * 0.05, peak_max * 1.35],
                showgrid=False, showticklabels=False, color=theme["text"],
                zeroline=True, zerolinecolor=theme["grid"],
            ),
            plot_bgcolor=theme["bg"], paper_bgcolor=theme["bg"],
            margin=dict(l=40, r=40, t=50, b=40), height=380, showlegend=False,
        )
        return fig

    # --------------------------------------------------------------- 13C

    @classmethod
    def render_13c_spectrum(cls, peaks: List[Dict[str, Any]], dark_mode: bool = True) -> go.Figure:
        low, high = cls.RANGE_13C
        x = np.linspace(low, high, cls.SAMPLES_13C)
        y = np.zeros_like(x)

        for peak in peaks:
            shift = float(peak.get("shift", 20.0))
            y += cls._lorentzian(x, shift, 1.0, cls.LINEWIDTH_PPM_13C)

        theme = cls._theme(dark_mode)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines",
            line=dict(color="#38bdf8" if dark_mode else "#0369a1", width=1.4),
            name="13C",
            hovertemplate="δ %{x:.2f} ppm<extra></extra>",
        ))

        span = high - low
        shifts = [float(p.get("shift", 20.0)) for p in peaks]
        levels = cls._annotation_offsets(shifts, span)
        peak_max = float(y.max()) if len(y) else 1.0

        for peak, shift, level in zip(peaks, shifts, levels):
            height = cls._peak_height(x, y, shift, window=cls.LINEWIDTH_PPM_13C * 3)
            fig.add_annotation(
                x=shift, y=height,
                text=f"{peak.get('assignment', '')}<br>{shift:.1f} ppm",
                showarrow=True, arrowhead=1, arrowsize=0.8,
                arrowcolor=theme["text"], ax=0, ay=-26 - level * 24,
                font=dict(color=theme["title"], size=9),
                bgcolor=theme["label_bg"], bordercolor="#38bdf8", borderwidth=1,
            )

        fig.update_layout(
            title=dict(
                text="Simuliertes 13C-NMR (protonenentkoppelt, CDCl3)",
                font=dict(family="Outfit, sans-serif", size=16, color=theme["title"]),
            ),
            xaxis=dict(
                title="Chemische Verschiebung δ (ppm)",
                range=[high, low],
                gridcolor=theme["grid"], color=theme["text"], zeroline=False,
            ),
            yaxis=dict(
                title="Intensität",
                range=[-peak_max * 0.05, peak_max * 1.35],
                showgrid=False, showticklabels=False, color=theme["text"],
                zeroline=True, zerolinecolor=theme["grid"],
            ),
            plot_bgcolor=theme["bg"], paper_bgcolor=theme["bg"],
            margin=dict(l=40, r=40, t=50, b=40), height=380, showlegend=False,
        )
        return fig
