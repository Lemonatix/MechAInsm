import numpy as np
import plotly.graph_objects as go
from typing import List, Dict, Any

class NMRRenderer:
    """
    Simulates and renders interactive 1H-NMR and 13C-NMR spectra using Plotly.
    Applies Lorentzian peak shapes to make them look like real spectrometer outputs.
    """
    
    @staticmethod
    def _lorentzian(x: np.ndarray, x0: float, area: float, width: float = 0.015) -> np.ndarray:
        """
        Generates a Lorentzian peak profile.
        """
        # Height corresponding to the target integral area
        height = (2.0 * area) / (np.pi * width)
        return height * (width**2) / (4.0 * (x - x0)**2 + width**2)

    @classmethod
    def render_1h_spectrum(cls, peaks: List[Dict[str, Any]], dark_mode: bool = True) -> go.Figure:
        # Define x-range for 1H: standard is -0.5 to 11.0 ppm
        x = np.linspace(-0.5, 11.0, 5000)
        y = np.zeros_like(x)
        
        # Spectrometer frequency (e.g. 400 MHz) to convert J coupling constants to ppm
        freq_mhz = 400.0
        
        for peak in peaks:
            shift = peak.get("shift", 1.0)
            mult = peak.get("multiplicity", "s")
            integ = float(peak.get("integration", 1))
            assignment = peak.get("assignment", "")
            
            # Simple simulation of coupling splits based on multiplicity
            # Singlet: 1 peak at shift
            # Doublet: 2 peaks at shift +/- (J / 2 * freq)
            # Triplet: 3 peaks in 1:2:1 ratio
            # Multiplet: broad peak or simple group
            sub_peaks = []
            
            if mult == "d" or mult == "dd":
                # Typical J = 7.0 Hz coupling
                j_ppm = 7.0 / freq_mhz
                sub_peaks = [
                    (shift - j_ppm/2.0, integ/2.0, 0.015),
                    (shift + j_ppm/2.0, integ/2.0, 0.015)
                ]
            elif mult == "t":
                j_ppm = 7.0 / freq_mhz
                sub_peaks = [
                    (shift - j_ppm, integ * 0.25, 0.015),
                    (shift, integ * 0.5, 0.015),
                    (shift + j_ppm, integ * 0.25, 0.015)
                ]
            elif mult == "q":
                j_ppm = 7.0 / freq_mhz
                sub_peaks = [
                    (shift - 1.5*j_ppm, integ * 0.125, 0.015),
                    (shift - 0.5*j_ppm, integ * 0.375, 0.015),
                    (shift + 0.5*j_ppm, integ * 0.375, 0.015),
                    (shift + 1.5*j_ppm, integ * 0.125, 0.015)
                ]
            elif mult == "m":
                # Multiplet: broad hump (wider peak width)
                sub_peaks = [(shift, integ, 0.05)]
            else:
                # Singlet (s) or broad (br s)
                sub_peaks = [(shift, integ, 0.015)]
                
            for s_shift, s_integ, s_width in sub_peaks:
                y += cls._lorentzian(x, s_shift, s_integ, s_width)
                
        # Build Plotly Figure
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode='lines',
            line=dict(color='#ef4444' if dark_mode else '#be123c', width=2),
            name="1H-NMR Signal",
            hoverinfo='x+text',
            text=[f"Shift: {val:.2f} ppm" for val in x]
        ))
        
        # Add peak annotations / assignments
        for peak in peaks:
            shift = peak.get("shift", 1.0)
            integ = peak.get("integration", 1)
            mult = peak.get("multiplicity", "s")
            assign = peak.get("assignment", "")
            
            fig.add_annotation(
                x=shift,
                y=max(cls._lorentzian(np.array([shift]), shift, float(integ))),
                text=f"{assign}<br>{integ}H, {mult}",
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=-40,
                font=dict(color="#f8fafc" if dark_mode else "#0f172a", size=9),
                bgcolor="rgba(15, 23, 42, 0.85)" if dark_mode else "rgba(255, 255, 255, 0.85)",
                bordercolor="#ef4444"
            )
            
        # Standard NMR layout: X-axis runs BACKWARDS (11.0 down to -0.5)
        bg_color = "#030508" if dark_mode else "#ffffff"
        grid_color = "rgba(255, 255, 255, 0.05)" if dark_mode else "rgba(0, 0, 0, 0.05)"
        text_color = "#94a3b8" if dark_mode else "#475569"
        
        fig.update_layout(
            title=dict(
                text="Simuliertes 1H-NMR Spektrum (400 MHz, CDCl3)",
                font=dict(family="Outfit, sans-serif", size=16, color="#f8fafc" if dark_mode else "#0f172a")
            ),
            xaxis=dict(
                title="Chemische Verschiebung δ (ppm)",
                autorange="reversed", # Reversed X axis!
                range=[11.0, -0.5],
                gridcolor=grid_color,
                color=text_color,
                zeroline=False
            ),
            yaxis=dict(
                title="Intensität (arbitrary units)",
                showgrid=False,
                showticklabels=False,
                color=text_color,
                zeroline=True,
                zerolinecolor=grid_color
            ),
            plot_bgcolor=bg_color,
            paper_bgcolor=bg_color,
            margin=dict(l=40, r=40, t=50, b=40),
            height=380,
            showlegend=False
        )
        return fig

    @classmethod
    def render_13c_spectrum(cls, peaks: List[Dict[str, Any]], dark_mode: bool = True) -> go.Figure:
        # Define x-range for 13C: standard is -10 to 220 ppm
        x = np.linspace(-10, 220, 10000)
        y = np.zeros_like(x)
        
        # 13C peaks are drawn as very sharp lines
        for peak in peaks:
            shift = peak.get("shift", 20.0)
            y += cls._lorentzian(x, shift, 1.0, 0.25) # narrow peak
            
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode='lines',
            line=dict(color='#38bdf8' if dark_mode else '#0369a1', width=1.5),
            name="13C-NMR Signal"
        ))
        
        # Add peak labels
        for peak in peaks:
            shift = peak.get("shift", 20.0)
            assign = peak.get("assignment", "")
            fig.add_annotation(
                x=shift,
                y=max(cls._lorentzian(np.array([shift]), shift, 1.0, 0.25)),
                text=f"{assign}<br>{shift:.1f} ppm",
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=-35,
                font=dict(color="#f8fafc" if dark_mode else "#0f172a", size=9),
                bgcolor="rgba(15, 23, 42, 0.85)" if dark_mode else "rgba(255, 255, 255, 0.85)",
                bordercolor="#38bdf8"
            )
            
        # 13C Layout: Reversed axis (220 down to -10)
        bg_color = "#030508" if dark_mode else "#ffffff"
        grid_color = "rgba(255, 255, 255, 0.05)" if dark_mode else "rgba(0, 0, 0, 0.05)"
        text_color = "#94a3b8" if dark_mode else "#475569"
        
        fig.update_layout(
            title=dict(
                text="Simuliertes 13C-NMR Spektrum (Protonen-entkoppelt, CDCl3)",
                font=dict(family="Outfit, sans-serif", size=16, color="#f8fafc" if dark_mode else "#0f172a")
            ),
            xaxis=dict(
                title="Chemische Verschiebung δ (ppm)",
                autorange="reversed", # Reversed X axis!
                range=[220.0, -10.0],
                gridcolor=grid_color,
                color=text_color,
                zeroline=False
            ),
            yaxis=dict(
                title="Intensität",
                showgrid=False,
                showticklabels=False,
                color=text_color,
                zeroline=True,
                zerolinecolor=grid_color
            ),
            plot_bgcolor=bg_color,
            paper_bgcolor=bg_color,
            margin=dict(l=40, r=40, t=50, b=40),
            height=380,
            showlegend=False
        )
        return fig
