"""Settings shared by every script in this project.

Paths are relative to the project folder (uctp-llm/), so run the scripts from there:
    cd ~/work/uctp-llm && python scripts/build_dataset.py

Note on Thai text: the source timetables are Thai Excel workbooks, so the patterns below that parse them
(sheet names, weekday letters, titles, programme names) must stay in Thai. Each one is glossed in English.
Instructor names never appear in the code: name corrections live in data/private/name_fix.json, which is
not committed (see .gitignore).
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent

# Raw timetable files: copy the faculty's timetable folder ("ตารางสอน") here so that files sit in
#   data/raw/ปีการศึกษา 25xx/T1-xx/*.xlsx  (or .xls)    ("ปีการศึกษา" = academic year, Buddhist era)
RAW_DIR = Path(os.environ.get("UCTP_RAW_DIR", ROOT / "data" / "raw"))
PRIVATE_DIR = ROOT / "data" / "private"      # name <-> code map; never commit, never send to an LLM
# Coded dataset (instructor codes only). On the faculty machine this is data/processed (built by Phase 1).
# In the public repository it is dataset/processed (the release made by scripts/make_release.py).
# UCTP_DATA_DIR overrides both, e.g. export UCTP_DATA_DIR=release/uctp-crru-v1/processed
_local = ROOT / "data" / "processed"
_public = ROOT / "dataset" / "processed"
PROCESSED_DIR = Path(os.environ.get("UCTP_DATA_DIR", _local if _local.exists() or not _public.exists() else _public))
RESULTS_DIR = Path(os.environ.get("UCTP_RESULTS_DIR", ROOT / "results"))   # results_smoke for the pipeline test
LOG_DIR = ROOT / "logs"

# Scope of the problem (see the problem-definition Doc)
TERMS_INCLUDED = ("T1", "T2")          # T3 (summer) is out of scope
WEEKDAYS = ["จ", "อ", "พ", "ฤ", "ศ"]   # Mon, Tue, Wed, Thu, Fri; Sat/Sun meetings are flagged and dropped
N_PERIODS = 13                          # periods per day from 2569 (08:30-21:30)


def period_minutes(term: str) -> int:
    """Length of one period: 50 min up to academic year 2568, 60 min from 2569."""
    year = 2500 + int(term.split("-")[1])
    return 60 if year >= 2569 else 50


# Sheets in the combined workbook that are NOT the main bachelor timetable: GE courses, weekend
# programme (ส-อา), summaries (สรุป), loads (LOAD, โหลด), room/instructor/student views (ตาราง...),
# electives (เอกเลือก), re-registration (ลงแก้), PA, the Chiang Rai campus sheet (เชียงราย)
SKIP_SHEET_PATTERN = (r"GE|ส-อา|สรุป|Sheet|LOAD|ตาราง(ห้อง|อาจารย์|ใช้ห้อง|นศ)|เอกเลือก|ลงแก้|PA|เชียงราย|โหลด")
GE_SHEET_PATTERN = r"GE"

# Instructor-name cleaning. Academic titles to strip: Asst./Assoc./Full Professor, Lecturer and their
# abbreviations (ผศ., รศ., ศ., อจ., อ.), and Dr. (ดร.)
TITLE_PATTERN = (r"^\s*(ผู้ช่วยศาสตราจารย์|รองศาสตราจารย์|ศาสตราจารย์|อาจารย์|ผศ\.|รศ\.|ศ\.|อจ\.|อ\.)?\s*(ดร\.)?\s*")
# strings in the instructor column that are not a person: internship, changed, co-operative education,
# vacant, not offered, closed
NAME_SKIP_WORDS = ["ฝึกงาน", "เปลี่ยนแปลง", "สหกิจ", "ว่าง", "ไม่เปิด", "ปิด", "nan"]
EXTERNAL_WORDS = ["อาจารย์พิเศษ"]          # guest lecturer
# notes found in the instructor column: "term changed", "66", "computer-engineering staff", "Dr"
NAME_JUNK = {"ปรับเปลี่ยนภาคเรียน", "66", "คณาจารย์วิศวกรรมคอมพิวเตอร์", "ดร"}
# a name key containing any of these is a note, not a person ("combined", "whole programme", "moved",
# "students should", "graphic", "design")
NAME_JUNK_SUBSTR = ["รวม", "ทั้งสาขา", "ย้าย", "ให้นักศึกษา", "กราฟิก", "ดีไซน์"]
# a name key starting with this ("faculty of ...") is another faculty teaching the section (external)
EXTERNAL_PREFIX = "คณะ"
# spelling variants of the same person -> canonical first name. These are real names, so they are kept
# out of the code, in data/private/name_fix.json ({"variant": "canonical", ...}), which is never committed.
def _load_name_fix():
    import json
    f = PRIVATE_DIR / "name_fix.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    if RAW_DIR.exists():   # only matters when building the dataset from the raw workbooks (Phase 1)
        print(f"note: {f} not found; instructor-name spelling variants will not be merged")
    return {}


NAME_FIX = _load_name_fix()

# Programme name in the timetable -> short code (renamed curricula map to one code): computer engineering
# (network track), computer engineering, computer science, information technology, business computer,
# digital technology for business, graphic design, digital media technology, media arts and design, AI
PROGRAM_MAP = [
    (r"วิศวกรรมคอมพิวเตอร์\s*\(เครือข่าย\)", "CPE-NET"),
    (r"วิศวกรรมคอมพิวเตอร์", "CPE"),
    (r"วท\.คอม|วิทย์คอม", "CS"),
    (r"เทคโน\s*สนเทศ|ท\.สารสนเทศ", "IT"),
    (r"คอมธุรกิจ", "BC"),
    (r"เทคโน\.?ดิจิทัลเพื่อธุรกิจ", "DTB"),
    (r"กราฟิกดีไซน์", "GD"),
    (r"เทคโนโลยีสื่อดิจิทัล", "DMT"),
    (r"สื่อศิลปะและการออกแบบ", "MAD"),
    (r"ปัญญาประดิษฐ์", "AI"),
]

# ---------------------------------------------------------------- Phase 2: constraint checker
REFERENCE_DIR = PROCESSED_DIR.parent / "reference"   # data/reference, dataset/reference or <release>/reference
ROOMS_FILE = REFERENCE_DIR / "rooms.csv"     # 18 rooms of building 49 with seats (2569 room-booking file)

CLOSED_SLOTS = {("พ", p) for p in range(8, 13)}   # H6: Wednesday ("พ") periods 8-12 (activity time)
MAX_PERIODS_PER_DAY = 11                           # H12: instructors and student groups
SOFT_DAY_LIMIT = 8                                 # S5/S8: periods above this per day are squared
CONSECUTIVE_LIMIT = 4                              # S12
FREE_DAY_LOAD_LIMIT = 32                           # S13 applies only if weekly load <= this
LUNCH_PERIOD = 5                                   # S11 (12:30-13:30 from 2569)
EVENING_PERIODS = range(10, 14)                    # S14 (17:30-21:30 from 2569)

# S10: gaps for general-education (GE) sections, taught as one 3-period block
GE_BLOCK = 3
GE_PERIODS = range(1, 10)                          # periods where a GE block may sit (daytime)
GE_TARGET_HOURS = {"lecturer": 17, "program_chair": 19, "associate_admin": 14.5, "top_admin": 0}
GROUP_GE_MIN_BLOCKS = 2                            # S10b: free 3-period blocks wanted per group
GROUP_GE_YEAR_LEVELS = (1, 2)                      # S10b applies to these year levels

# ---------------------------------------------------------------- Phase 3: objective weights (faculty policy)
# Soft-constraint weights used by every solver and in every comparison. Defaults only; the faculty decides.
SOFT_WEIGHTS = {
    "S2_over_seats": 1,            # per student above normal seats
    "S5_instr_day_over8": 10,      # per squared period above 8 in a day (instructor)
    "S8_group_day_over8": 10,      # same for student groups
    "S8_group_gaps": 2,            # per idle period between classes of a group in a day
    "S11_lunch_periods": 5,        # per session covering the lunch period
    "S12_instr_consecutive": 5,    # per period beyond 4 in a row (instructor)
    "S12_group_consecutive": 5,    # same for student groups
    "S13_no_free_day": 20,         # per instructor with no free weekday (load <= 32 periods)
    "S14_evening_periods": 3,      # per period in periods 10-13
}
CPSAT_TIME_LIMIT_S = 300           # per term
WORKER_MEM_GB = float(os.environ.get("UCTP_WORKER_MEM_GB", 0))   # optional data-memory cap per worker (GB),
                                    # 0 = off; a dead worker is handled anyway (runner.Evaluator.collect)
CPSAT_WORKERS = 8                  # keep moderate on a shared server

# ---------------------------------------------------------------- learned defaults (learned.py)
HISTORY_WINDOW_TERMS = 6       # learn from the 6 terms (3 years) before the target term
ROOM_SET_TOP_K = 3             # P_s = the course's 3 most used rooms; other same-type rooms -> B_s
UNAVAILABLE_MIN_TERMS = 4      # slots never taught count as "likely unavailable" only if taught in >= 4 of 6 terms
SOFT_WEIGHTS.update({
    "S1_room_rank": 2,                 # per rank step in P_s; a backup room costs |P_s| steps
    "S3_time_preference": 1,           # per instructor-period, (1 - pref)
    "S15_learned_unavailable": 30,     # per instructor-period in a slot never taught (soft H7, faculty decision)
    "S16_lecture_before_lab": 5,       # per lab session before a lecture session of the same section (see below)
})
# S16: a section with lecture and lab hours whose sessions use a Lecture room and a LAB room should have the
# lecture first (earlier day, or the same day at an earlier period). In the real timetables 84% of such
# sections did (232 of 277; all of them from 2567 on). Sessions in rooms of the same type, or outside
# building 49, are not affected.

# ---------------------------------------------------------------- experiment protocol (one place for every script)
# Terms are written as in runner.parse_terms ("T1-65..T2-68" = every term from T1-65 to T2-68).
TRAIN_TERMS = ["T1-65..T2-68"]          # fitness during design (LLM evolution, LLM4AD, irace, Kempe tuning)
VAL_TERMS = ["T1-63..T2-64"]            # choice of the final heuristic of each design run
TEST_TERMS = ["T1-69", "T2-69"]         # main test (never seen during design)
OLD_TEST_TERMS = ["T1-60..T2-62"]       # second test on older terms (never seen during design)
BUDGET_SECONDS = 20.0                   # CPU seconds per run during design (fitness and validation)
P_KEMPE = 0.3                           # Kempe-chain probability of the Kempe SA baseline (scripts/tune_kempe.py)
SEEDS = dict(                           # seed ranges (runner.parse_seeds); design seeds are set by each script
    test_short="100-119",               # 20 s and 60 s on TEST_TERMS
    test_long="100-139",                # 240 s on TEST_TERMS
    test_old="100-109",                 # 60 s on OLD_TEST_TERMS
)
LLM_MAIN = "qwen3.8:27b"                # main model; second models in experiments/run_all.sh


def split():
    """dict name -> list of terms of the protocol; raises if two sets overlap (no term may be seen twice)."""
    s = {n: parse_terms(v) for n, v in (("train", TRAIN_TERMS), ("val", VAL_TERMS), ("test", TEST_TERMS),
                                         ("old_test", OLD_TEST_TERMS))}
    names = list(s)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = set(s[a]) & set(s[b])
            if both:
                raise ValueError(f"{a} and {b} terms overlap: {sorted(both)}")
    return s


def parse_terms(spec):
    """['T1-65..T2-68', 'T1-69'] -> list of terms."""
    out = []
    for part in spec:
        if ".." in part:                                       # T1-65..T2-68
            a, b = part.split("..")
            ya, yb = int(a[3:]), int(b[3:])
            all_t = [f"T{s}-{y}" for y in range(ya, yb + 1) for s in (1, 2)]
            out += all_t[all_t.index(a):all_t.index(b) + 1]
        else:
            out.append(part)
    return out
