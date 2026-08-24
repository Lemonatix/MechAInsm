"""
Regelbibliothek: Mechanismen als Folgen atomgemappter Reaktions-SMARTS.

Reihenfolge = Prioritaet. Spezifischere Regeln stehen vor allgemeineren,
damit z.B. Carbonsaeure + Hydroxid als Saeure-Base-Reaktion erkannt wird
und nicht als Substitution.

Konvention fuer Produkt-Templates: Ladung und H-Zahl werden IMMER explizit
angegeben, wenn sie sich aendern. RDKit uebernimmt sonst stillschweigend die
Werte des Edukt-Atoms, was zu falschen Summenformeln fuehrt.
"""

from core.engine import Rule, Step

# Wiederkehrende Substruktur-Muster
CARBONSAEURE = "[CX3](=[OX1])[OX2H1]"
ALKOHOL = "[OX2H1][CX4]"
WASSER = "[OX2H2]"
HYDROXID = "[OX1H1-]"
ALKOHOLAT = "[OX1H0-][CX4]"
HALOGENALKAN_PRIM_SEK = "[CX4;H1,H2,H3][F,Cl,Br,I]"
HALOGENALKAN_TERT = "[CX4;H0]([#6])([#6])([#6])[Cl,Br,I]"
ACYLCHLORID = "[CX3](=[OX1])[Cl]"
ESTER = "[CX3](=[OX1])[OX2H0][CX4]"
ALDEHYD = "[CX3H1](=[OX1])[#6]"
KETON = "[#6][CX3](=[OX1])[#6]"
ALKEN_TERMINAL = "[CH2X3]=[CX3;!$([CX3]=[OX1])]"
HALOGENWASSERSTOFF = "[F,Cl,Br,I;H1;X1]"
AMIN_PRIMAER = "[NX3;H2][CX4]"


RULES: tuple[Rule, ...] = (

    # --- Saeure-Base ------------------------------------------------------
    Rule(
        key="saeure_base",
        name="Saeure-Base-Reaktion (Neutralisation)",
        reaction_type="Protonenuebertragung",
        conditions="waessrige Loesung, Raumtemperatur",
        educt_smarts=CARBONSAEURE,
        reagent_smarts=HYDROXID,
        educt_role="Carbonsaeure",
        reagent_role="Hydroxid-Ion",
        note="Die Neutralisation ist der Veresterung kinetisch weit ueberlegen; "
             "mit Hydroxid als Reagenz findet keine Veresterung statt.",
        steps=(
            Step(
                "Das Hydroxid-Ion deprotoniert die Carbonsaeure. Das entstehende "
                "Carboxylat-Ion ist durch Mesomerie ueber beide Sauerstoffatome "
                "stabilisiert, die Reaktion daher praktisch irreversibel.",
                "[CX3:1](=[OX1:2])[OX2H1:3].[OX1H1-:4]"
                ">>[C:1](=[O:2])[O-1H0:3].[O+0H2:4]",
            ),
        ),
    ),

    # --- Nucleophile Acyl-Substitution ------------------------------------
    Rule(
        key="fischer_veresterung",
        name="Fischer-Veresterung",
        reaction_type="Nucleophile Acyl-Substitution (saeurekatalysiert)",
        conditions="H2SO4 (kat.), Rueckfluss, Wasserentzug",
        educt_smarts=CARBONSAEURE,
        reagent_smarts=ALKOHOL,
        educt_role="Carbonsaeure",
        reagent_role="Alkohol",
        proton_catalysis=True,
        note="Gleichgewichtsreaktion (PADPED-Mechanismus). Das Gleichgewicht wird "
             "durch Ueberschuss eines Edukts oder Entfernen des Wassers verschoben.",
        steps=(
            Step(
                "Protonierung des Carbonylsauerstoffs durch den Saeurekatalysator. "
                "Das mesomeriestabilisierte Kation ist am Carbonylkohlenstoff "
                "deutlich elektrophiler als die neutrale Carbonsaeure.",
                "[CX3:1](=[OX1:2])[OX2H1:3]>>[C:1](=[O+1H1:2])[O+0H1:3]",
            ),
            Step(
                "Nucleophiler Angriff des Alkohol-Sauerstoffs am Carbonylkohlenstoff. "
                "Der Kohlenstoff wechselt von sp2 nach sp3; es entsteht ein "
                "tetraedrisches Intermediat mit positiv geladenem Alkoxonium.",
                "[CX3:1](=[O+1H1:2])[OX2H1:3].[OX2H1:4][CX4:5]"
                ">>[C:1]([O+0H1:2])([O+0H1:3])[O+1H1:4][C:5]",
            ),
            Step(
                "Protonentransfer vom Alkoxonium auf eine der beiden Hydroxygruppen. "
                "Erst dadurch entsteht mit Wasser eine gute Abgangsgruppe.",
                "[CX4:1]([OX2H1:2])([OX2H1:3])[O+1H1:4][CX4:5]"
                ">>[C:1]([O+1H2:2])([O+0H1:3])[O+0H0:4][C:5]",
            ),
            Step(
                "Abspaltung von Wasser aus dem tetraedrischen Intermediat. Es bildet "
                "sich ein Oxocarbenium-Ion, das durch den Ether-Sauerstoff "
                "mesomeriestabilisiert ist.",
                "[CX4:1]([O+1H2:2])([OX2H1:3])[OX2H0:4][CX4:5]"
                ">>[C:1](=[O+1H1:3])[O+0H0:4][C:5].[O+0H2:2]",
            ),
            Step(
                "Deprotonierung des Oxocarbenium-Ions. Der Saeurekatalysator wird "
                "zurueckgewonnen, der Ester liegt vor.",
                "[CX3:1](=[O+1H1:2])[OX2H0:3][CX4:4]"
                ">>[C:1](=[O+0H0:2])[O+0H0:3][C:4]",
            ),
        ),
    ),

    Rule(
        key="ester_verseifung",
        name="Esterverseifung (basische Hydrolyse, BAC2)",
        reaction_type="Nucleophile Acyl-Substitution (basisch)",
        conditions="NaOH (stoechiometrisch), waessrig, Erwaermen",
        educt_smarts=ESTER,
        reagent_smarts=HYDROXID,
        educt_role="Ester",
        reagent_role="Hydroxid-Ion",
        note="Anders als die Veresterung irreversibel, weil der letzte Schritt das "
             "mesomeriestabilisierte Carboxylat liefert.",
        steps=(
            Step(
                "Nucleophiler Angriff des Hydroxid-Ions am Carbonylkohlenstoff. "
                "Es entsteht ein tetraedrisches Alkoxid-Intermediat.",
                "[CX3:1](=[OX1:2])[OX2H0:3][CX4:4].[OX1H1-:5]"
                ">>[C:1]([O-1H0:2])([O+0H0:3][C:4])[O+0H1:5]",
            ),
            Step(
                "Zusammenbruch des tetraedrischen Intermediats: Die Carbonyl-"
                "Doppelbindung bildet sich zurueck, das Alkoholat wird als "
                "Abgangsgruppe frei.",
                "[CX4:1]([OX1H0-:2])([OX2H0:3][CX4:4])[OX2H1:5]"
                ">>[C:1](=[O+0H0:2])[O+0H1:5].[O-1H0:3][C:4]",
            ),
            Step(
                "Irreversibler Protonentransfer: Das stark basische Alkoholat "
                "deprotoniert die Carbonsaeure. Damit ist das Gleichgewicht "
                "vollstaendig auf die Produktseite gezogen.",
                "[CX3:1](=[OX1:2])[OX2H1:3].[OX1H0-:4][CX4:5]"
                ">>[C:1](=[O:2])[O-1H0:3].[O+0H1:4][C:5]",
            ),
        ),
    ),

    Rule(
        key="acylchlorid_alkohol",
        name="Veresterung mit Saeurechlorid",
        reaction_type="Nucleophile Acyl-Substitution (Additions-Eliminierung)",
        conditions="Base (z.B. Pyridin), Raumtemperatur",
        educt_smarts=ACYLCHLORID,
        reagent_smarts=ALKOHOL,
        educt_role="Saeurechlorid",
        reagent_role="Alkohol",
        note="Chlorid ist eine weit bessere Abgangsgruppe als Hydroxid; die "
             "Reaktion laeuft ohne Katalysator und praktisch vollstaendig ab.",
        steps=(
            Step(
                "Nucleophiler Angriff des Alkohols am Carbonylkohlenstoff des "
                "Saeurechlorids. Es entsteht ein zwitterionisches tetraedrisches "
                "Intermediat.",
                "[CX3:1](=[OX1:2])[Cl:3].[OX2H1:4][CX4:5]"
                ">>[C:1]([O-1H0:2])([Cl:3])[O+1H1:4][C:5]",
            ),
            Step(
                "Zusammenbruch des Intermediats unter Abspaltung von Chlorid. "
                "Zurueck bleibt der protonierte Ester.",
                "[CX4:1]([OX1H0-:2])([Cl:3])[O+1H1:4][CX4:5]"
                ">>[C:1](=[O+0H0:2])[O+1H1:4][C:5].[Cl-1H0:3]",
            ),
            Step(
                "Das freigesetzte Chlorid deprotoniert den Ester. Als Nebenprodukt "
                "entsteht Chlorwasserstoff, der von der Hilfsbase abgefangen wird.",
                "[CX3:1](=[OX1:2])[O+1H1:3][CX4:4].[Cl-1:5]"
                ">>[C:1](=[O:2])[O+0H0:3][C:4].[Cl+0H1:5]",
            ),
        ),
    ),

    Rule(
        key="acylchlorid_amin",
        name="Amidbildung aus Saeurechlorid",
        reaction_type="Nucleophile Acyl-Substitution (Additions-Eliminierung)",
        conditions="Base (z.B. Pyridin) oder Aminueberschuss, Raumtemperatur",
        educt_smarts=ACYLCHLORID,
        reagent_smarts=AMIN_PRIMAER,
        educt_role="Saeurechlorid",
        reagent_role="primaeres Amin",
        note="Amine sind bessere Nucleophile als Alkohole; die Amidbildung ist "
             "wegen der Mesomeriestabilisierung des Amids besonders beguenstigt.",
        steps=(
            Step(
                "Nucleophiler Angriff des Amin-Stickstoffs am Carbonylkohlenstoff. "
                "Es entsteht ein zwitterionisches tetraedrisches Intermediat.",
                "[CX3:1](=[OX1:2])[Cl:3].[NX3H2:4][CX4:5]"
                ">>[C:1]([O-1H0:2])([Cl:3])[N+1H2:4][C:5]",
            ),
            Step(
                "Abspaltung von Chlorid unter Rueckbildung der Carbonyl-"
                "Doppelbindung. Es liegt das N-protonierte Amid vor.",
                "[CX4:1]([OX1H0-:2])([Cl:3])[N+1H2:4][CX4:5]"
                ">>[C:1](=[O+0H0:2])[N+1H2:4][C:5].[Cl-1H0:3]",
            ),
            Step(
                "Deprotonierung des Stickstoffs durch das Chlorid-Ion. Das Amid "
                "ist gebildet, Chlorwasserstoff faellt als Nebenprodukt an.",
                "[CX3:1](=[OX1:2])[N+1H2:3][CX4:4].[Cl-1:5]"
                ">>[C:1](=[O:2])[N+0H1:3][C:4].[Cl+0H1:5]",
            ),
        ),
    ),

    # --- Nucleophile Addition an Carbonyl ---------------------------------
    Rule(
        key="halbacetal",
        name="Halbacetalbildung",
        reaction_type="Nucleophile Addition an die Carbonylgruppe",
        conditions="H+ (kat.), Raumtemperatur",
        educt_smarts=ALDEHYD,
        reagent_smarts=ALKOHOL,
        educt_role="Aldehyd",
        reagent_role="Alkohol",
        proton_catalysis=True,
        note="Das Halbacetal steht mit den Edukten im Gleichgewicht. Erst ein "
             "zweiter Alkoholaequivalent-Schritt fuehrt zum Vollacetal.",
        steps=(
            Step(
                "Protonierung des Carbonylsauerstoffs. Der Aldehyd wird dadurch am "
                "Carbonylkohlenstoff stark elektrophil.",
                "[CX3H1:1](=[OX1:2])[#6:3]>>[C:1](=[O+1H1:2])[#6:3]",
            ),
            Step(
                "Nucleophiler Angriff des Alkohols am Carbonylkohlenstoff unter "
                "Ausbildung des sp3-Zentrums.",
                "[CX3:1](=[O+1H1:2])[#6:3].[OX2H1:4][CX4:5]"
                ">>[C:1]([O+0H1:2])([#6:3])[O+1H1:4][C:5]",
            ),
            Step(
                "Deprotonierung des Alkoxoniums. Der Katalysator wird "
                "zurueckgewonnen, das Halbacetal liegt vor.",
                "[CX4:1][O+1H1:2][CX4:3]>>[C:1][O+0H0:2][C:3]",
            ),
        ),
    ),

    # --- Nucleophile Substitution -----------------------------------------
    Rule(
        key="sn2_hydroxid",
        name="SN2-Substitution mit Hydroxid",
        reaction_type="Bimolekulare nucleophile Substitution",
        conditions="polar-aprotisches Loesungsmittel, Raumtemperatur",
        educt_smarts=HALOGENALKAN_PRIM_SEK,
        reagent_smarts=HYDROXID,
        educt_role="Halogenalkan (primaer/sekundaer)",
        reagent_role="Hydroxid-Ion",
        note="Konzertiert ueber einen fuenfbindigen Uebergangszustand: Rueckseiten-"
             "angriff mit Inversion der Konfiguration (Walden-Umkehr).",
        steps=(
            Step(
                "Rueckseitenangriff des Hydroxid-Ions am Kohlenstoff, waehrend die "
                "Kohlenstoff-Halogen-Bindung bricht. Bindungsbildung und -bruch "
                "erfolgen in einem einzigen Schritt ueber den Uebergangszustand; "
                "die Konfiguration am Reaktionszentrum wird invertiert.",
                "[CX4;H1,H2,H3:1][F,Cl,Br,I:2].[OX1H1-:3]"
                ">>[C:1][O+0H1:3].[*-1:2]",
            ),
        ),
    ),

    Rule(
        key="williamson",
        name="Williamson-Ethersynthese",
        reaction_type="Bimolekulare nucleophile Substitution",
        conditions="Alkoholat in trockenem Loesungsmittel",
        educt_smarts=HALOGENALKAN_PRIM_SEK,
        reagent_smarts=ALKOHOLAT,
        educt_role="Halogenalkan (primaer/sekundaer)",
        reagent_role="Alkoholat",
        note="Funktioniert nur mit primaeren (bedingt sekundaeren) Halogenalkanen; "
             "bei tertiaeren dominiert die E2-Eliminierung.",
        steps=(
            Step(
                "Rueckseitenangriff des Alkoholats am Kohlenstoff unter "
                "gleichzeitigem Bruch der Kohlenstoff-Halogen-Bindung. Es entsteht "
                "der Ether, das Halogenid wird als Abgangsgruppe frei.",
                "[CX4;H1,H2,H3:1][F,Cl,Br,I:2].[OX1H0-:3][CX4:4]"
                ">>[C:1][O+0H0:3][C:4].[*-1:2]",
            ),
        ),
    ),

    Rule(
        key="sn1_hydrolyse",
        name="SN1-Hydrolyse",
        reaction_type="Monomolekulare nucleophile Substitution",
        conditions="waessrig, polar-protisch, Raumtemperatur",
        educt_smarts=HALOGENALKAN_TERT,
        reagent_smarts=WASSER,
        educt_role="tertiaeres Halogenalkan",
        reagent_role="Wasser",
        extra_species=("O",),
        note="Geschwindigkeitsbestimmend ist die Ionisierung; das Nucleophil "
             "taucht im Geschwindigkeitsgesetz nicht auf. Ueber das planare "
             "Carbenium-Ion entsteht ein Racemat.",
        steps=(
            Step(
                "Geschwindigkeitsbestimmende heterolytische Spaltung der "
                "Kohlenstoff-Halogen-Bindung. Es entsteht ein planares, "
                "hyperkonjugativ stabilisiertes tertiaeres Carbenium-Ion.",
                "[CX4;H0:1]([#6:2])([#6:3])([#6:4])[Cl,Br,I:5]"
                ">>[C+1:1]([#6:2])([#6:3])[#6:4].[*-1:5]",
            ),
            Step(
                "Schneller nucleophiler Angriff eines Wassermolekuels am "
                "Carbenium-Ion. Der Angriff erfolgt von beiden Seiten der Ebene "
                "gleich wahrscheinlich.",
                "[C+1:1].[OX2H2:2]>>[C+0:1][O+1H2:2]",
            ),
            Step(
                "Abgabe des Protons an ein weiteres Wassermolekuel. Der tertiaere "
                "Alkohol ist gebildet, das Proton liegt als Oxonium-Ion vor.",
                "[CX4:1][O+1H2:2].[OX2H2:3]>>[C:1][O+0H1:2].[O+1H3:3]",
            ),
        ),
    ),

    # --- Eliminierung ------------------------------------------------------
    Rule(
        key="e2_alkoholat",
        name="E2-Eliminierung",
        reaction_type="Bimolekulare Eliminierung",
        conditions="starke Base (Alkoholat), erhoehte Temperatur",
        educt_smarts="[C;H1,H2,H3][CX4;H0]([#6])([#6])[Cl,Br,I]",
        reagent_smarts=ALKOHOLAT,
        educt_role="tertiaeres Halogenalkan",
        reagent_role="Alkoholat (Base)",
        note="Bei tertiaeren Halogenalkanen verdraengt die Eliminierung die "
             "Substitution. Nach Zaitsev entsteht bevorzugt das hoeher "
             "substituierte Alken.",
        steps=(
            Step(
                "Konzertierte Eliminierung: Die Base entfernt ein beta-staendiges "
                "Proton, waehrend gleichzeitig das Halogenid austritt und sich die "
                "Kohlenstoff-Kohlenstoff-Doppelbindung ausbildet. Das erfordert "
                "eine antiperiplanare Anordnung von H und Abgangsgruppe.",
                "[C;H1,H2,H3:1][CX4;H0:2][Cl,Br,I:3].[OX1H0-:4][CX4:5]"
                ">>[C:1]=[C:2].[*-1:3].[O+0H1:4][C:5]",
            ),
        ),
    ),

    # --- Elektrophile Addition --------------------------------------------
    Rule(
        key="hx_addition",
        name="Elektrophile Addition von Halogenwasserstoff",
        reaction_type="Elektrophile Addition (Markownikow)",
        conditions="wasserfrei, Raumtemperatur",
        educt_smarts=ALKEN_TERMINAL,
        reagent_smarts=HALOGENWASSERSTOFF,
        educt_role="Alken",
        reagent_role="Halogenwasserstoff",
        note="Regioselektivitaet nach Markownikow: Das Proton addiert so, dass das "
             "stabilere (hoeher substituierte) Carbenium-Ion entsteht.",
        steps=(
            Step(
                "Die Doppelbindung greift das Proton des Halogenwasserstoffs an. "
                "Das Proton addiert an das endstaendige, weniger substituierte "
                "Kohlenstoffatom, sodass das stabilere hoeher substituierte "
                "Carbenium-Ion entsteht (Markownikow-Regel).",
                "[CH2X3:1]=[CX3:2].[F,Cl,Br,I;H1;X1:3]"
                ">>[CH3:1][C+1:2].[*-1:3]",
            ),
            Step(
                "Das Halogenid-Ion greift das Carbenium-Ion an und bildet die "
                "Kohlenstoff-Halogen-Bindung. Das Additionsprodukt liegt vor.",
                "[C+1:1].[F,Cl,Br,I;-1:2]>>[C+0:1][*+0:2]",
            ),
        ),
    ),
)


def rule_by_key(key: str) -> Rule | None:
    for rule in RULES:
        if rule.key == key:
            return rule
    return None
