"""Macaque cortical cell-type composition constraints from Chen et al. (2023).

Source: Ao Chen et al., "Single-cell spatial transcriptome reveals cell-type organization
in the macaque cortex", Cell 186(17):3726-3743 (2023), doi:10.1016/j.cell.2023.06.009
(CC BY 4.0). Area-level normalized neuronal compositions are derived from Table S5
(`mmc5.xlsx`, sha256 7903754359423734665db961af564b747c103afb6bb75ffd6759a79cd4102fa3,
3 monkeys pooled). Laminar S/M/D SST/PVALB ratios are provisional n=1 values from portal
sample `monkey_f001` (`M` is None in agranular F1/F2/F7).

Truth gate: transcriptomic abundance constrains population counts/fractions ONLY; it does
NOT constrain synaptic weights, compartment targeting, or dipole geometry.
"""

from __future__ import annotations

from typing import Literal

PROVENANCE: dict[str, object] = {
    "citation": "Chen et al., Cell 186(17):3726-3743 (2023)",
    "doi": "10.1016/j.cell.2023.06.009",
    "license": "CC BY 4.0",
    "mmc5_sha256": "7903754359423734665db961af564b747c103afb6bb75ffd6759a79cd4102fa3",
    "laminar_smd_n_animals": 1,
    "laminar_smd_provisional": True,
    "constrains_synaptic_weights": False,
    "constrains_compartment_targeting": False,
    "constrains_dipole_geometry": False,
}

# Exact normalized neuronal compositions from mmc5.xlsx (sum = 1.0 per area).
CHEN2023_AREA_NEURONAL_COMPOSITIONS: dict[str, dict[str, float]] = {
    "V1": {"E": 0.8790142004647131, "PV": 0.04066740548457094, "SST": 0.042619861655438664, "VIP_total": 0.017634719211968203, "CHC": 0.0008322693992024495, "LAMP5": 0.00882712100743291, "RELN": 0.010404422776673727},
    "V2": {"E": 0.8604297132532961, "PV": 0.03855313599282302, "SST": 0.05158762254181366, "VIP_total": 0.023383355265478967, "CHC": 0.000968406430218697, "LAMP5": 0.010039026659137015, "RELN": 0.01503873985723265},
    "V3d": {"E": 0.8589660427091699, "PV": 0.03860350898869468, "SST": 0.049659191532299585, "VIP_total": 0.024682873087457022, "CHC": 0.0008545952513333745, "LAMP5": 0.010283457918906122, "RELN": 0.016950330512139372},
    "V3v": {"E": 0.859656179979151, "PV": 0.039577131843321046, "SST": 0.05024469317923114, "VIP_total": 0.023960931254824968, "CHC": 0.0011280364121252788, "LAMP5": 0.009953765912759475, "RELN": 0.015479261418587097},
    "V4": {"E": 0.8584054802843195, "PV": 0.04046189429726654, "SST": 0.05029233694596816, "VIP_total": 0.023521540262901378, "CHC": 0.0013170063004812357, "LAMP5": 0.01078022529459604, "RELN": 0.015221516614467087},
    "V4v": {"E": 0.8481755081524655, "PV": 0.04189610477626613, "SST": 0.05298820193942268, "VIP_total": 0.026038754567583283, "CHC": 0.0012382598284226525, "LAMP5": 0.01069816957805978, "RELN": 0.01896500115778},
    "MT": {"E": 0.846879258653584, "PV": 0.04653175252112296, "SST": 0.05120605069501227, "VIP_total": 0.02473198873444171, "CHC": 0.0012446624875079497, "LAMP5": 0.010883982919960018, "RELN": 0.01852230398837105},
    "MST": {"E": 0.8494737073417277, "PV": 0.04615616435775968, "SST": 0.05141124285431757, "VIP_total": 0.02328684127088771, "CHC": 0.001164655986991013, "LAMP5": 0.01117253546550138, "RELN": 0.017334852722815017},
    "TEO": {"E": 0.8400941130382469, "PV": 0.04565041996427623, "SST": 0.053301185040783856, "VIP_total": 0.029537409699519145, "CHC": 0.0016695970115146222, "LAMP5": 0.011106551069614728, "RELN": 0.01864072417604454},
    "LIPd": {"E": 0.8466536634397923, "PV": 0.04244795717710311, "SST": 0.05210863677519972, "VIP_total": 0.02573123207568994, "CHC": 0.0014638602033449398, "LAMP5": 0.011300043477046901, "RELN": 0.020294606851823053},
    "LIPv": {"E": 0.8434979632173933, "PV": 0.04634704847301559, "SST": 0.049861402367006535, "VIP_total": 0.026663774194325945, "CHC": 0.001735483404439945, "LAMP5": 0.011232434256514082, "RELN": 0.02066189408730447},
    "8Ad": {"E": 0.8388143785410198, "PV": 0.049729522102365455, "SST": 0.05022886591338308, "VIP_total": 0.023731634710796715, "CHC": 0.003220127396690253, "LAMP5": 0.012003456995614748, "RELN": 0.022272014340129972},
    "8Av": {"E": 0.8362782757148954, "PV": 0.049217527386541456, "SST": 0.04997154645041969, "VIP_total": 0.025473040261772648, "CHC": 0.0032721582017356614, "LAMP5": 0.011473893868260067, "RELN": 0.024313558116375013},
    "46d": {"E": 0.8516640307403116, "PV": 0.04186027199740304, "SST": 0.04913014430281321, "VIP_total": 0.024121557096429627, "CHC": 0.0031234783659018083, "LAMP5": 0.010297098467891397, "RELN": 0.019803419029249352},
    "46v": {"E": 0.8528929567398772, "PV": 0.04108373871180324, "SST": 0.04889860959225122, "VIP_total": 0.023906106624862863, "CHC": 0.003054479634108893, "LAMP5": 0.01026240511988968, "RELN": 0.01990170357720687},
    "F1": {"E": 0.8345625862821541, "PV": 0.05357461647962271, "SST": 0.05051262231386186, "VIP_total": 0.023385559837403987, "CHC": 0.002247892542324405, "LAMP5": 0.013862159790109472, "RELN": 0.021854562754523594},
    "F2": {"E": 0.8334425169889769, "PV": 0.05400078029919224, "SST": 0.05061171962801857, "VIP_total": 0.023740894083119343, "CHC": 0.0029858090363304975, "LAMP5": 0.013800814073336486, "RELN": 0.021417465891025975},
    "F7": {"E": 0.834898553802656, "PV": 0.05447630930968808, "SST": 0.051648956999024345, "VIP_total": 0.023043585029634096, "CHC": 0.0031260162871421786, "LAMP5": 0.012039476740713208, "RELN": 0.020767101831142037},
}

# Provisional n=1 laminar SST/PVALB ratios (monkey_f001); agranular F1/F2/F7 have M=None.
CHEN2023_PROVISIONAL_SMD_SST_PV: dict[str, dict[str, float | None]] = {
    "V1": {"S": 1.6884097454658675, "M": 0.5580775504547054, "D": 1.5835001490693812},
    "V2": {"S": 1.5249329673642291, "M": 0.8235977913397268, "D": 1.290051598288447},
    "V3d": {"S": 1.2796848621271806, "M": 0.6754278728606357, "D": 1.1339117314221048},
    "V3v": {"S": 1.4640897451530301, "M": 0.7286895674300254, "D": 1.1318292413182924},
    "V4": {"S": 1.4981228211316706, "M": 0.8146779303062301, "D": 1.227044404259594},
    "V4v": {"S": 1.5196702002355713, "M": 0.7422135161606268, "D": 1.123567440493682},
    "MT": {"S": 1.279875, "M": 0.5988823346786712, "D": 1.014115898959881},
    "MST": {"S": 1.2201653486700215, "M": 0.6146380913869793, "D": 1.1029098651525906},
    "TEO": {"S": 1.4091919940696813, "M": 0.6953258273626749, "D": 1.1530069185737095},
    "LIPd": {"S": 1.2684563758389262, "M": 0.7419354838709677, "D": 1.261081740544937},
    "LIPv": {"S": 1.1745910020449897, "M": 0.5646457268078889, "D": 1.0056179775280898},
    "8Ad": {"S": 1.045572541101817, "M": 0.7199124726477024, "D": 0.9610051993067591},
    "8Av": {"S": 1.061045531197302, "M": 0.661308840413318, "D": 0.8755296610169492},
    "46d": {"S": 1.2007643884892085, "M": 0.9813753581661891, "D": 1.12812395868044},
    "46v": {"S": 1.2486366165831941, "M": 0.955818540433925, "D": 1.1612164813603663},
    "F1": {"S": 0.9944169645918017, "M": None, "D": 0.8971578160059835},
    "F2": {"S": 0.9019607843137255, "M": None, "D": 0.8535821479838184},
    "F7": {"S": 0.9509422674244691, "M": None, "D": 0.9626339969372129},
}


def list_chen2023_areas() -> tuple[str, ...]:
    """Return sorted tuple of available macaque cortical areas."""
    return tuple(sorted(CHEN2023_AREA_NEURONAL_COMPOSITIONS))


def chen2023_area_composition(
    area: str,
    schema: Literal["full", "e_pv_sst_vip_other", "e_pv_sst"] = "e_pv_sst_vip_other",
    include_chc_in_pv: bool = False,
) -> dict[str, float]:
    """Return normalized neuronal cell-type fractions (summing to 1.0) for `area`."""
    if area not in CHEN2023_AREA_NEURONAL_COMPOSITIONS:
        raise KeyError(f"Unknown Chen 2023 area {area!r}; available={list_chen2023_areas()}")
    raw = dict(CHEN2023_AREA_NEURONAL_COMPOSITIONS[area])
    pv = raw["PV"] + (raw["CHC"] if include_chc_in_pv else 0.0)
    if schema == "full":
        return raw
    if schema == "e_pv_sst_vip_other":
        other = raw["LAMP5"] + raw["RELN"] + (0.0 if include_chc_in_pv else raw["CHC"])
        return {"E": raw["E"], "PV": pv, "SST": raw["SST"], "VIP": raw["VIP_total"], "Other_I": other}
    if schema == "e_pv_sst":
        tot = raw["E"] + pv + raw["SST"]
        return {"E": raw["E"] / tot, "PV": pv / tot, "SST": raw["SST"] / tot}
    raise ValueError(f"Unknown schema {schema!r}")


def chen2023_smd_sst_pv_ratios(area: str) -> dict[str, float | None]:
    """Return provisional n=1 S/M/D SST/PVALB ratios (M is None in agranular areas)."""
    if area not in CHEN2023_PROVISIONAL_SMD_SST_PV:
        raise KeyError(f"Unknown Chen 2023 area {area!r}")
    return dict(CHEN2023_PROVISIONAL_SMD_SST_PV[area])
