from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    behavior_db: Path
    ephys_root: Path
    openfield_root: Path
    behavior_metrics_db: Path = Path(r"F:\behavior_metrics.sqlite")
    atlas_dir: Path = Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"
    behavior_video_root: Path = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\VFT_data")

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            behavior_db=Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather"),
            ephys_root=Path(os.getenv("APP_EPHYS_ROOT", r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db")),
            openfield_root=Path(os.getenv("APP_OPENFIELD_ROOT", r"F:\Behavior")),
            behavior_metrics_db=Path(os.getenv("APP_BEHAVIOR_METRICS_DB", r"F:\behavior_metrics.sqlite")),
            atlas_dir=Path(os.getenv("APP_ATLAS_DIR", str(Path.home() / ".brainglobe" / "allen_mouse_25um_v1.2"))),
            behavior_video_root=Path(os.getenv(
                "APP_BEHAVIOR_VIDEO_ROOT",
                r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\VFT_data",
            )),
        )
