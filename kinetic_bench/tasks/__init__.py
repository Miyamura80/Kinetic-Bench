from .city import CrosswalkDelivery, HydrantPlate
from .home import FetchMug, HazardPatrol, MedicationRun
from .mobile import RecyclingSort, ShelfPick
from .utility import GaugeReading, InsulatorInspection, SolarInspection

TASKS = {t.id: t for t in (
    FetchMug, MedicationRun, HazardPatrol,
    InsulatorInspection, GaugeReading, SolarInspection,
    CrosswalkDelivery, HydrantPlate,
    ShelfPick, RecyclingSort,
)}
