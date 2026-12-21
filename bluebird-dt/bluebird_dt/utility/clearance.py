from __future__ import annotations

import re

from bluebird_dt.core import (
    Action,
    Aircraft,
    ClearanceAndResponse,
    Environment,
    FlightPlan,
    HoldParameters,
    Route,
)
from bluebird_dt.core.action import ActionValueType
from bluebird_dt.logger import logger
from bluebird_dt.utility.constants import QNE
from bluebird_dt.utility.convert import indicated_altitude_to_pressure_altitude
from bluebird_dt.utility.number import round_nearest, shortest_heading_direction

phonetic = {
    "A": "alpha",
    "B": "bravo",
    "C": "charlie",
    "D": "delta",
    "E": "echo",
    "F": "foxtrot",
    "G": "golf",
    "H": "hotel",
    "I": "india",
    "J": "juliett",
    "K": "kilo",
    "L": "lima",
    "M": "mike",
    "N": "november",
    "O": "oscar",
    "P": "papa",
    "Q": "quebec",
    "R": "romeo",
    "S": "sierra",
    "T": "tango",
    "U": "uniform",
    "V": "victor",
    "W": "whiskey",
    "X": "x-ray",
    "Y": "yankee",
    "Z": "zulu",
    "0": "zero",
    "1": "wun",
    "2": "too",
    "3": "tree",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "niner",
    ".": "decimal",
}

# A few IATA airport codes: some apparent modifications, perhaps for phonetic clearances E.g. EGPH - Endinbrugh.
# Consider importing from external resource.
WAYPOINTS: dict[str, str] = {
    "ADN": "Aberdeen",
    "BKY": "Barkway",
    "BEL": "Belfast",
    "BEN": "Benbecular",
    "BHD": "Berryhead",
    "BIG": "Biggin",
    "BOV": "Bovingdon",
    "BCN": "Brecon",
    "BPK": "Brookmans Park",
    "CLN": "Clackton",
    "CPT": "Compton",
    "DTY": "Daventry",
    "DCS": "Deanscross",
    "DET": "Detling",
    "DVR": "Dover",
    "DUD": "Dundonald",
    "GAM": "Gamston",
    "GOW": "Glasgow",
    "GWC": "Goodwood",
    "DUF": "Great Dun Fell",
    "GLO": "Green Lowther",
    "HEN": "Henton",
    "HON": "Honily",
    "IOM": "Isle of Man",
    "JSY": "Jersey",
    "LAM": "Lamborne",
    "LND": "Lands end",
    "LON": "London",
    "LYD": "Lydd",
    "MAC": "MACHRIHANISH",
    "MCT": "MANCHESTER",
    "MAY": "Mayfield",
    "MID": "Midhurst",
    "NEW": "Newcastle",
    "OCK": "Ockham",
    "OTR": "Ottringham",
    "PTH": "Perth",
    "POL": "Pole hill",
    "SAB": "Saint abbs",
    "SFD": "Seaford",
    "SAM": "Southampton",
    "STN": "Stornoway",
    "STU": "Strumble",
    "SUM": "Sumburgh",
    "TLA": "Talla",
    "TIR": "Tiree",
    "TNT": "Trent",
    "TRN": "Turnberry",
    "WAL": "Wallasey",
    "WIK": "Wick",
    "WOD": "Woodley",
    "LL": "Heathrow",
    "EGLL": "Heathrow",
    "KK": "Gatwick",
    "EGKK": "Gatwick",
    "SS": "Stan-sted",
    "EGSS": "Stan-sted",
    "EGLC": "London City",
    "EGGW": "LUTON",
    "GW": "LUTON",
    "EHAM": "Amsterdam",
    "KJFK": "New York",
    "KALT": "Atlanta",
    "EIDW": "Dublin",
    "EGCC": "MANCHESTER",
    "EGBB": "BIRMINGHAM",
    "EGAA": "BELFAST",
    "EGPF": "Glasgow",
    "EGPD": "Aberdeen",
    "EGPH": "Endinbrugh",
    "EGNX": "East midlands",
    "EGNM": "Leeds Bradford",
    "EGGD": "Bristol",
}

operators = {
    "AAB": ["ABG", "a b g"],
    "AAC": ["Army air", "armyair", "ENGLISH"],
    "AAD": ["Ambassador", "ambassador"],
    "AAG": ["Atlantic", "Atlantic"],
    "AAL": ["American", "American", "AMERICAN"],
    "AAR": ["Asiana", "asiana"],
    "AAW": ["Afriqiyah", "afrik iyaa"],
    "ABD": ["Atlanta", "atlanta"],
    "ABQ": ["Pakblue", "pakblue"],
    "ABR": ["Contract", "contract"],
    "ABX": ["Abex", "a becks"],
    "ACA": ["Air canada", "aircanada", "AMERICAN"],
    "ACX": ["Loadmaster", "loadmaster"],
    "ADB": ["Antonov bureau", "Antonov bureau"],
    "ADH": ["Heron", "Heron"],
    "AEA": ["Europa", "Europa"],
    "AEE": ["Aegean", "a jee an"],
    "AEL": ["Air europe", "aireurope"],
    "AEU": ["Flystar", "flystar"],
    "AFL": ["Aeroflot", "aeroflot"],
    "AFR": ["Air france", "airfrance"],
    "AHO": ["Air Hamburg", "air hamburg"],
    "AIA": ["Avies", "a vees"],
    "AIC": ["Air india", "airindia"],
    "AIN": ["Fly Cargo", "fly cargo"],
    "AJK": ["Bambi", "Bambi"],
    "AJM": ["Jamaica", "Jamaica"],
    "ALK": ["Srilankan", "srilankan"],
    "AMB": ["Civil air ambulance", "civil air ambulance"],
    "AMC": ["Air malta", "airmalta"],
    "AMT": ["Am Tran", "amtran", "AMERICAN"],
    "AMX": ["Aeromexico", "aero mexico"],
    "ANA": ["All nippon", "all nippon"],
    "ANE": ["Nostru Air", "nostru air"],
    "ANZ": ["New Zealand", "NewZealand"],
    "ARA": ["Arik Air", "arik air"],
    "ARG": ["Argentina", "argentina"],
    "ATJ": ["Snoopy", "Snoopy"],
    "ATX": ["Airtax", "air tax"],
    "AUA": ["Austrian", "Austrian"],
    "AUR": ["Ayline", "ayline"],
    "AVB": ["Beaupair", "beaupair"],
    "AWC": ["Zap", "zap"],
    "AWE": ["Cactus", "cactus", "AMERICAN"],
    "AXN": ["Alexandros", "Alexandros"],
    "AYY": ["Lupus", "LooPuss"],
    "AZA": ["Alitalia", "Alitalia"],
    "AZE": ["Arcus Air", "Arcusair"],
    "AZW": ["Air Zimbabwe", "Airzimbabwe"],
    "BAE": ["Felix", "felix"],
    "BAW": ["Speed bird", "speedbird", "ENGLISH"],
    "BBC": ["Bangladesh", "Bangladesh"],
    "BBD": ["Blue Cargo", "blue cargo"],
    "BBO": ["Baboo", "baboo"],
    "BCI": ["Blue Island", "Blue island"],
    "BCS": ["Eurotrans", "Eurotrans"],
    "BCY": ["City Ireland", "cityireland"],
    "BDN": ["Gauntlet", "Gauntlet"],
    "BEE": ["Jersey", "Jersy", "ENGLISH"],
    "BEL": ["Beeline", "bee line"],
    "BER": ["Air berlin", "airBerlin"],
    "BGH": ["Balkan holidays", "Balkanholidays"],
    "BID": ["Binair", "bin air"],
    "BLE": ["Blue Berry", "blue berry"],
    "BLF": ["Bluefin", "blue fin"],
    "BLX": ["Bluescan", "bluescan"],
    "BMI": ["Baby", "baby"],
    "BMM": ["Atlas Blue", "atlas blue"],
    "BMR": ["Midland", "midland"],
    "BNW": ["British north", "britisnorth", "AMERICAN"],
    "BOE": ["Boeing", "boeing"],
    "BOO": ["Bookajet", "book a jet"],
    "BOS": ["Mistral", "mistral"],
    "BOX": ["German Cargo", "german cargo"],
    "BPA": ["Blue panorama", "blue panorama"],
    "BRE": ["Aviabreeze", "aviabreeze"],
    "BRO": ["Broadsword", "broadsword"],
    "BRU": ["Belarus Air", "belarus air"],
    "BTI": ["Air Baltic", "air baltic"],
    "BTU": ["Rolls", "rolls"],
    "BWA": ["Caribbean Airlines", "caribbean airlines"],
    "BWY": ["Broadway", "broadway", "ENGLISH"],
    "BZH": ["Brit air", "Britair", "ENGLISH"],
    "CAT": ["Aircat", "air cat"],
    "CCA": ["Air china", "airchina"],
    "CEG": ["Cega", "cega"],
    "CES": ["China Eastern", "china eastern"],
    "CFC": ["Can force", "canforce", "AMERICAN"],
    "CFD": ["Aeronaut", "aeronaut"],
    "CFE": ["Flyer", "flyer", "BRITISH"],
    "CFG": ["Condor", "condor"],
    "CFU": ["Min air", "minair", "ENGLISH"],
    "CIM": ["Cimber", "Kimber"],
    "CJA": ["Canjet", "canjet"],
    "CKS": ["Connie", "Connie"],
    "CLB": ["Calibrator", "Calibrator"],
    "CLF": ["Clifton", "Clifton"],
    "CLG": ["Chalair", "chalair"],
    "CLW": ["Central wings", "centralwings"],
    "CLX": ["Cargolux", "cargolux"],
    "CMB": ["Camber", "camber"],
    "CNO": ["Scanor", "scanor"],
    "COA": ["Continental", "continental", "AMERICAN"],
    "CPA": ["Cathay", "cathay"],
    "CPH": ["Champagne", "champagne"],
    "CRK": ["Bauhinia", "bow hinia"],
    "CRL": ["Corsair", "course air"],
    "CRX": ["Crossair", "crossair"],
    "CSA": ["CSA", "CSA"],
    "CSN": ["China Southern", "china southern"],
    "CTM": ["Cotam", "cotam"],
    "CTN": ["Croatia", "Croatia"],
    "CUB": ["Cub ana", "cubana"],
    "CWC": ["Challenge Cargo", "challenge cargo"],
    "CWL": ["Cranwell", "cranwell"],
    "CWY": ["Causeway", "cause way"],
    "CYP": ["Cyprus", "Cyprus"],
    "DAF": ["Danish air force", "danish airforce"],
    "DAH": ["Air algerie", "airalgerie"],
    "DAL": ["Delta", "delta", "AMERICAN"],
    "DCS": ["Twin Star", "twin star"],
    "DHK": ["World Express", "world express"],
    "DHL": ["DHL", "DHL"],
    "DHX": ["Dilmun", "dilmun"],
    "DLH": ["Lufthansa", "lufthansa"],
    "DMO": ["Domodeovo", "Domodeovo"],
    "DNM": ["Denim", "denim"],
    "DRD": ["Alada air", "alada air"],
    "DRT": ["Darta", "darta"],
    "DSR": ["Dairair", "dairair"],
    "DTA": ["Angola", "ang gola"],
    "DUB": ["Dubai", "Dubai"],
    "DWT": ["Darwin", "darwin"],
    "EAF": ["Euro charter", "Eurocharter"],
    "EAL": ["Star Wing", "star wing"],
    "EAT": ["Trans Europe", "trans europe"],
    "ECA": ["Eurocypria", "EuroCypria"],
    "ECN": ["Euro Continental", "euro continental"],
    "EDC": ["Saltire", "saltire"],
    "EDW": ["Edelweiss", "edelweiss"],
    "EFF": ["Emerald", "emerald"],
    "EGL": ["Prestige", "prestige"],
    "EIA": ["Evergreen", "evergreen"],
    "EIN": ["Shamrock", "shamrock"],
    "EJM": ["Jet Speed", "jet speed"],
    "ELL": ["Estonian", "Estonian"],
    "ELY": ["Elal", "elal"],
    "EMX": ["Euromanx", "Euromanx"],
    "ENZ": ["Enzo", "enzo"],
    "ESK": ["Relax", "relax"],
    "ETD": ["Ety Had", "Etihad"],
    "ETH": ["Ethiopian", "eeth ee opian"],
    "ETI": ["Jet Hawk", "jet hawk"],
    "ETP": ["Tester", "tester"],
    "EUK": ["Snowbird", "snowbird"],
    "EVA": ["Eva", "A va"],
    "EWG": ["Eurowings", "Eurowings"],
    "EXM": ["Exam", "exam"],
    "EXS": ["Channex", "channex", "AMERICAN"],
    "EXT": ["Executive", "executive"],
    "EZE": ["Eastflight", "eastflight"],
    "EZS": ["Topswiss", "topswiss"],
    "EZY": ["Easy", "easy", "ENGLISH"],
    "FAF": ["French air force", "French airforce"],
    "FAH": ["Blue strip", "blue strip"],
    "FAT": ["Farner", "farner"],
    "FCA": ["Jet set", "jet set"],
    "FDX": ["Fedex", "fedex", "AMERICAN"],
    "FFD": ["First flight", "firstflight"],
    "FHY": ["Freebird", "freebird"],
    "FIN": ["Finnair", "Finnair"],
    "FKI": ["Kiel Air", "keel air"],
    "FLJ": ["Flairjet", "flair jet"],
    "FLT": ["Flight line", "flightline"],
    "FMY": ["French Army", "french army"],
    "FNF": ["Finnish Airforce", "finnish air force"],
    "FOB": ["Ford air", "fordair"],
    "FOR": ["Formula", "formula"],
    "FPG": ["Tag aviation", "tag aviation"],
    "FRA": ["Rushton", "Rushton"],
    "FSD": ["Flugservice", "flugservice"],
    "FUA": ["Futura", "futura"],
    "FYG": ["Flying group", "flying group"],
    "GAC": ["Dream Team", "dream team"],
    "GAF": ["German air force", "german airforce"],
    "GBL": ["GB airways", "GB airways", "ENGLISH"],
    "GDK": ["Goldeck Flug", "goldeck flug"],
    "GEC": ["Lufthansa cargo", "lufthansa cargo"],
    "GES": ["Gestair", "gestair"],
    "GFA": ["Gulf air", "gulfair"],
    "GIA": ["Indonesia", "in don ees ea"],
    "GMA": ["Gamma", "gamma"],
    "GMI": ["Germania", "germania"],
    "GNY": ["German navy", "german navy"],
    "GOJ": ["Gojet", "gojet"],
    "GOM": ["Gomel", "gomel"],
    "GRE": ["Greece airways", "greece airways"],
    "GRL": ["Greenland", "greenland"],
    "GSM": ["Globespan", "globespan"],
    "GSW": ["Arrow Jet", "arrow jet"],
    "GTH": ["Gotham", "gotham"],
    "GTI": ["Giant", "giant"],
    "GWI": ["German wings", "Germanwings"],
    "GWL": ["Great Wall", "great wall"],
    "HAF": ["Hellenic airforce", "hellenic airforce"],
    "HAT": ["Taxi bird", "taxibird"],
    "HCC": ["czech holidays", "czech holidays"],
    "HDA": ["Dragon", "dragon"],
    "HEJ": ["Hellas jet", "hellasjet"],
    "HFY": ["Sky Flyer", "sky flyer"],
    "HGR": ["Hang", "hang"],
    "HKY": ["Herky", "herky"],
    "HLF": ["Hapaglloyd", "hapaglloyd"],
    "HLX": ["Yellow Cab", "Yellow Cab"],
    "HMS": ["Hemus air", "hemusair"],
    "HOP": ["Air Hop", "air hop"],
    "HSG": ["Sky Dolphin", "sky dolphin"],
    "HVN": ["Vietnam Airlines", "vietnam airlines"],
    "HWY": ["Hiway", "highway"],
    "IAM": ["Italian Airforce", "italian airforce"],
    "IBE": ["Iberia", "Iberia"],
    "IBK": ["Nortrans", "nortrans"],
    "ICB": ["Ice bird", "icebird"],
    "ICE": ["Ice air", "iceair"],
    "ICL": ["Cal", "cal"],
    "IFA": ["Red angle", "redangle"],
    "IFT": ["Interflight", "interflight"],
    "IJM": ["Jet Management", "jet management"],
    "IMX": ["Zimex", "zimex"],
    "IRA": ["Iranair", "iran air"],
    "IRL": ["Irish", "Irish"],
    "ISK": ["Intersky", "intersky"],
    "ISS": ["Air Italy", "air italy"],
    "IWD": ["Iberworld", "iberworld"],
    "JAF": ["Beauty", "beauty"],
    "JAG": ["Jet Alliance", "jet alliance"],
    "JAI": ["Jet Airways", "jet airways"],
    "JAL": ["Japan air", "japan air"],
    "JAR": ["Airlink", "airlink"],
    "JAT": ["JAT", "jat"],
    "JCB": ["JCB", "JCB"],
    "JDI": ["Jedi", "jedi"],
    "JEF": ["Jetflite", "Jetflite"],
    "JFK": ["Keenair", "keenair"],
    "JGN": ["Joint guardian", "jointguardian"],
    "JKK": ["Spanair", "spanair"],
    "JTR": ["Jester", "jester"],
    "JXT": ["Vannin", "vannin"],
    "KAC": ["Kuwaiti", "Kuwaiti"],
    "KAL": ["Korean air", "koreanair"],
    "KFR": ["Kingfisher", "king fisher"],
    "KHB": ["Dalavia", "dalavia"],
    "KKK": ["Atlasjet", "Atlas Jet"],
    "KLM": ["KLM", "KLM"],
    "KQA": ["Kenya", "Kenya"],
    "KRF": ["Kittyhawk", "Kittyhawk", "ENGLISH"],
    "KYV": ["Air Kibris", "Airkibris"],
    "KZR": ["Astana Line", "astana line"],
    "LAA": ["Libair", "libe air"],
    "LAE": ["Lanco", "lanco"],
    "LAN": ["Lan Chile", "lan chile"],
    "LBC": ["Albanian", "albanian"],
    "LCO": ["LAN Chile Cargo", "lan chile cargo"],
    "LCT": ["Stellair", "stellair"],
    "LDA": ["Lauda air", "Laudaair"],
    "LDI": ["Lauda Italy", "Laudaitaly"],
    "LEE": ["Javelin", "javelin"],
    "LGL": ["Lux air", "luxair"],
    "LIL": ["Lithuania air", "Lithuania air"],
    "LKS": ["Airlin", "airlin"],
    "LMJ": ["Masterjet", "master jet"],
    "LNQ": ["Fastlink", "fast link"],
    "LNX": ["Lonex", "lonex"],
    "LOG": ["Logan", "logan"],
    "LOT": ["Pollot", "pollot"],
    "LOV": ["Loveair", "loveair"],
    "LTE": ["Fun jet", "funjet"],
    "LTU": ["LTU", "LTU"],
    "LXR": ["Air Luxor", "Airluxor"],
    "LZB": ["Flying Bulgaria", "Flyingbulgaria"],
    "MAH": ["Malev", "malev"],
    "MAS": ["Malaysian", "Malaysian"],
    "MAU": ["Air mauritius", "air mauritius"],
    "MCD": ["Air Med", "air med"],
    "MDG": ["Air Madagascar", "air mad a gas car"],
    "MDI": ["Delta Ice", "delta ice"],
    "MDT": ["Midnight", "midnight"],
    "MEA": ["Cedar jet", "cedarjet"],
    "MJE": ["Emjet", "emjet"],
    "MKA": ["Kruger air", "Krugerair"],
    "MMD": ["Mermaid", "mermaid"],
    "MNB": ["Black sea", "blacksea"],
    "MNL": ["Miniliner", "mini liner"],
    "MON": ["Monarch", "monarch", "ENGLISH"],
    "MOV": ["Mov air", "movair"],
    "MPD": ["Red comet", "redcomet"],
    "MPH": ["Martin air", "Martinair"],
    "MPJ": ["Mapjet", "map jet"],
    "MSR": ["Egyptair", "egyptair"],
    "MUA": ["Murray air", "Murrayair"],
    "MXA": ["Mexicana", "mexicana"],
    "MXY": ["Myjet", "myjet"],
    "MYO": ["Mayoral", "mayoral"],
    "NAF": ["Netherlands air forc", "Netherlands airforce"],
    "NAX": ["Norshuttle", "norshuttle"],
    "NCA": ["Nippon cargo", "nipponcargo"],
    "NEX": ["Neatax", "neatax"],
    "NFA": ["North flying", "northflying"],
    "NIG": ["Aeroline", "aeroline"],
    "NJE": ["Fraction", "fraction"],
    "NLY": ["Flyniki", "fly nicky"],
    "NMB": ["Air Namibia", "air nam ib ea"],
    "NOW": ["Norwegian", "Norwegian"],
    "NPT": ["Neptune", "neptune"],
    "NRD": ["North rider", "northrider"],
    "NRN": ["Netherlands navy", "netherlandsnavy"],
    "NTR": ["Nitro", "nitro"],
    "NVD": ["Nordvind", "nord vind"],
    "NVR": ["Navigator", "navigator"],
    "NVY": ["Navy", "navy"],
    "NWA": ["Northwest", "northwest"],
    "OAE": ["Omni Express", "omni express"],
    "OAI": ["Torline", "tour line"],
    "OAL": ["Olympic", "Olympic"],
    "OAS": ["Orchid", "orchid"],
    "OCN": ["O Bird", "o bird"],
    "OHY": ["Onur air", "onurair"],
    "OJT": ["Orystar", "orystar"],
    "OLT": ["Oltra", "oltra"],
    "OOM": ["Zoom", "zoom"],
    "ORF": ["Oman", "oman"],
    "OVA": ["Aeronova", "aeronova"],
    "OXE": ["Oxoe", "oxo"],
    "OXF": ["Oxford", "oxford"],
    "PAC": ["Polar", "polar"],
    "PCH": ["Pilatus wings", "pilatuswings"],
    "PGA": ["Portugalia", "Portugalia"],
    "PGL": ["Premiere", "premiere"],
    "PGT": ["Sunturk", "sunturk"],
    "PHV": ["New bird", "newbird"],
    "PIA": ["Pakistan", "Pakistan"],
    "POE": ["Porter Air", "porter air"],
    "QAF": ["Amiri", "amiri"],
    "QAJ": ["Dagobert", "dagobert"],
    "QFA": ["Quantas", "quantas"],
    "QID": ["Quid", "quid"],
    "QTR": ["Qatari", "Cat arr ee"],
    "RAE": ["Regional europe", "regional Europe"],
    "RAM": ["Royalair maroc", "royalair Maroc"],
    "RCH": ["Reach", "reach"],
    "REA": ["Aer Arann", "airAran"],
    "REI": ["Ray aviation", "rayaviation"],
    "RFR": ["raf air", "Rafair"],
    "RJA": ["Jordanian", "Jordanin"],
    "ROF": ["Romanian Air Force", "Romanian Air Force"],
    "ROT": ["Tarom", "Tarom"],
    "RPX": ["Rapex", "rapex"],
    "RRF": ["Kitty", "kitty"],
    "RRL": ["Merlin", "Merlin"],
    "RRR": ["Ascot", "Ascot"],
    "RSF": ["Arsaf", "Arsaf"],
    "RVL": ["Air Vallee", "air valley"],
    "RVR": ["Raven", "raven"],
    "RYR": ["Ryanair", "Ryanair"],
    "SAA": ["Springbok", "springbok"],
    "SAF": ["Singa", "singa"],
    "SAS": ["Scandanavian", "Scandanavian"],
    "SAZ": ["Swiss ambulance", "swissambulance"],
    "SCM": ["Screamer", "screamer"],
    "SDL": ["Skydrift", "Skydrift"],
    "SFB": ["Air sofia", "airSofia"],
    "SHF": ["Vortex", "vortex"],
    "SHT": ["Shuttle", "shuttle"],
    "SIA": ["Singapore", "Singapore"],
    "SKS": ["Skyservice", "skyservice"],
    "SMX": ["Aliexpress", "alley express"],
    "SNB": ["Sterling", "sterling"],
    "SNM": ["Servizi Aerei", "servitsi airai"],
    "SOO": ["Southern Air", "southern air"],
    "SPR": ["Speedair", "speedair"],
    "SQC": ["Singcargo", "singcargo"],
    "SRR": ["Whitestar", "whitestar"],
    "SSP": ["Starspeed", "starspeed"],
    "STK": ["Stobart", "stobart", "ENGLISH"],
    "STU": ["Luxliner", "luxliner"],
    "SUI": ["Swiss air force", "swiss airforce"],
    "SUS": ["Sunscan", "sunscan"],
    "SVA": ["Saudia", "Saudia"],
    "SVH": ["Silver", "silver"],
    "SVK": ["Slovakia", "slovakia"],
    "SWG": ["Sunwing", "sun wing"],
    "SWN": ["Air sweden", "airsweden"],
    "SWQ": ["Swiftflight", "swift flight"],
    "SWR": ["Swiss", "Swiss"],
    "SWT": ["Swift", "swift"],
    "SXN": ["Saxonair", "saxonair"],
    "SYR": ["Syrianair", "syrian air"],
    "TAM": ["TAM", "tam"],
    "TAP": ["Air portugal", "airPortugal"],
    "TAR": ["Tune air", "tuneair"],
    "TAY": ["Quality", "quality"],
    "TCV": ["Caboverde", "cab o verd"],
    "TCX": ["Kestrel", "kestrel"],
    "TFL": ["Arkefly", "arkefly"],
    "THA": ["Thai", "Thai"],
    "THT": ["Tahiti airlines", "tahitiairlines"],
    "THY": ["Turkish", "Turkish"],
    "TJS": ["Tyroljet", "tirrol jet"],
    "TLB": ["Triple A", "Triple A"],
    "TOM": ["tomjet", "Tomjet"],
    "TRA": ["Transavia", "transavia"],
    "TRJ": ["Trans Euro", "transeuro"],
    "TSC": ["Transat", "transat"],
    "TSI": ["Transport air", "transportair"],
    "TUA": ["Turkmenistan", "turkmenistan"],
    "TUI": ["too e jet", "Too e jet"],
    "TWI": ["Tailwind", "tailwind"],
    "TYR": ["Tyrolean", "Tyrolean"],
    "UAE": ["Emirates", "emirates"],
    "UAF": ["Uniforce", "uniforce"],
    "UAL": ["United", "united", "AMERICAN"],
    "UJT": ["Uni-Jet", "uni jet"],
    "UPA": ["Foyle", "foil"],
    "UPS": ["UPS", "UPS", "AMERICAN"],
    "UZB": ["Uzbek", "Uzz Bek"],
    "VAA": ["Eurovan", "euro van"],
    "VAL": ["Voyageur", "voyageur"],
    "VDA": ["Volga dnepr", "Volga dnepr"],
    "VEA": ["Vega airlines", "vega airlines"],
    "VIK": ["Swedjet", "swedjet"],
    "VIR": ["Virgin", "virgin", "ENGLISH"],
    "VIZ": ["Aeroviz", "aero viz"],
    "VJS": ["Vista Jet", "vista jet"],
    "VJT": ["Vista", "vista"],
    "VKG": ["Viking", "viking"],
    "VKH": ["Delphi", "delphi"],
    "VLE": ["Vola", "vola"],
    "VLG": ["Vueling", "Vweyling"],
    "VLM": ["Rubens", "Rubens"],
    "VMP": ["Vampire", "vampire"],
    "VRG": ["Varig", "varig"],
    "VSB": ["Vickers", "vickers"],
    "VUE": ["Flightvue", "flightvue"],
    "VYT": ["Anglesea", "Anglesea"],
    "WDG": ["Watchdog", "watchdog"],
    "WDL": ["WDL", "WDL"],
    "WEA": ["White Eagle", "white eagle"],
    "WGP": ["Grand Prix", "grond pree"],
    "WIF": ["Wideroe", "wideroe"],
    "WLX": ["West lux", "westlux"],
    "WOA": ["World", "world"],
    "WOW": ["Wowair", "wowair"],
    "WZZ": ["Wizz air", "wizzair"],
    "XLA": ["Expo", "expo"],
}

frequencies: dict[str, list[str]] = {}

DESCEND_PHRASEOLOGY: str = "dee send"


def spell_phonetically(spelled_output: str) -> str:
    """
    Break up a string and read out phonetically character by character
    """
    return " ".join([phonetic[character.capitalize()] for character in spelled_output])


def flight_level_phraseology(flight_level: int) -> str:
    value_string = str(int(flight_level))
    suffix = ""

    if len(value_string) == 3 and value_string[-2:] == "00":
        value_string, suffix = value_string[0], " hundred"

    return spell_phonetically(value_string) + suffix


def heading_phraseology(heading: float) -> str:
    """
    Read out a heading digit by digit: CAP 413 never uses "hundred" for headings
    """
    value_string = f"{int(heading) % 360 or 360:03d}"
    suffix = " degrees" if value_string[-1] == "0" else ""

    return spell_phonetically(value_string) + suffix


def squawk_phraseology(code: int) -> str:
    """
    Read out a transponder code: whole thousands as "(number) thousand", as in CAP 413, otherwise digit by digit
    """
    value_string = f"{code:04d}"
    suffix = ""

    if value_string[0] != "0" and value_string[1:] == "000":
        value_string, suffix = value_string[0], " thousand"

    return spell_phonetically(value_string) + suffix


def altitude_phraseology(altitude_ft: int) -> str:
    """
    Read out an altitude in feet following CAP 413, e.g. 3500 -> "tree thousand five hundred",
    11000 -> "wun wun thousand". The altitude is rounded to the nearest 500 feet.
    """
    altitude = int(round_nearest(altitude_ft, 500))
    thousands, hundreds = divmod(altitude, 1000)
    hundreds //= 100

    parts: list[str] = []
    if thousands:
        parts.append(f"{spell_phonetically(str(thousands))} thousand")
    if hundreds:
        parts.append(f"{spell_phonetically(str(hundreds))} hundred")

    return " ".join(parts) if parts else spell_phonetically("0")


def beautify_callsign(callsign: str) -> str:
    """
    Read out a callsign in full, with the operator's name for an airline callsign: three letters, then a digit
    """
    callsign = callsign.replace("-", "")

    if re.match(r"[A-Z]{3}[0-9]", callsign) and callsign[:3] in operators:
        return f"{operators[callsign[:3]][0]} {spell_phonetically(callsign[3:])}"

    return spell_phonetically(callsign)


def aircraft_for_clearance(callsign: str, environment: Environment) -> Aircraft:
    """
    The aircraft a clearance is issued to, or a placeholder if the callsign is not in the environment
    """
    aircraft: Aircraft | None = environment.aircraft.get(callsign, None)

    if aircraft is None:
        logger.warning(f"Callsign {callsign} unavailable in environment.", stacklevel=3)
        aircraft = Aircraft(
            lat=0,
            lon=0,
            fl=0,
            heading=0,
            flight_plan=FlightPlan(route=Route(["ALPHA", "BRAVO"])),
            callsign=callsign,
        )

    return aircraft


def route_direct_phraseology(value: ActionValueType, on_route: bool) -> list[str]:
    """
    Clearance parts for route_direct_to, naming the fix or fixes
    """
    fixes = value if isinstance(value, list) else [str(value)]
    names = ", ".join(WAYPOINTS.get(fix, str(fix)) for fix in fixes)
    return ["route direct" if on_route else "resume own navigation", names]


def text_phraseology(action: Action, environment: Environment) -> ClearanceAndResponse:
    """
    Generate clearance that would be issued for an action with matching response

    An ATC clearance is an authorisation for an aircraft to proceed under
    specific conditions within controlled airspace.  This clearance would be
    issued to a pilot, who then responds with a read-back.

    The clearance depend primarily on the action, but can also depend on the
    current state of the aircraft and its flight plan. For example, an action to
    change flight level to FL200 could either be issued as "climb flight level
    200" or "descend flight level 200", depending on the altitude when the
    clearance was delivered.  This reference data is contained in the
    environment object.

    Parameters
    ----------
    action: Action
        Action to be converted to an ATC clearance
    environment: Environment
        Current state of the environment (in particular the Aircraft objects)

    Returns
    ----------
    clearance : str
        Clearance to be issued to a pilot
    response : str
        Expected pilot response (read-back) from an issued clearance

    Notes
    ----------
    Clearance and response are returned as a named tuple.

    Reference:
    https://www.faa.gov/air_traffic/publications/atpubs/aim_html/chap4_section_4.html
    "FAA: ATC Clearances and Aircraft Separation"
    """
    callsign: str = action.callsign
    action_kind: str = action.kind
    value: ActionValueType = action.value

    aircraft = aircraft_for_clearance(callsign, environment)

    fl = aircraft.fl
    cleared_fl = aircraft.cleared_fl

    clearance_parts: list[str] = []

    match action_kind:
        # vertical actions: "change_flight_level_to", "change_flight_level_by", "change_vertical_speed_to",
        #                   "descend_when_ready,level_by_fix", "descend_now,level_by_fix", "change_altitude_to"
        case "change_flight_level_to":
            assert isinstance(value, int)
            # Only for text clearance, (not phonetic clearance)
            direction = "climb" if value > fl else "descend"
            # Aircraft flight level stored as a float - change to int
            value_string = str(int(value))
            clearance_parts.extend([direction, "flight level", value_string])

        case "change_flight_level_by":
            # Possibly doesn't exist as a required action/clearance
            clearance_parts.extend(["change flight level by", str(value)])

        case "change_vertical_speed_to":
            assert isinstance(value, int)
            direction = "climb" if cleared_fl > fl else "descend"
            clearance_parts.extend([direction, "at", str(abs(value)), "feet per minute"])

        case "descend_when_ready,level_by_fix" | "descend_now,level_by_fix":
            assert isinstance(value, tuple)
            when_ready = "when ready " if action_kind.startswith("descend_when_ready") else ""
            level_by = "level by" if aircraft.on_route else "level abeam"
            fix = WAYPOINTS.get(value[1], value[1])
            clearance_parts.extend([f"{when_ready}descend flight level", str(int(value[0])), level_by, fix])

        case "expect_level_by_fix,climb" | "expect_level_by_fix,descend":
            assert isinstance(value, tuple)
            assert len(value) == 3
            direction = "climb" if action_kind.endswith("climb") else "descend"
            level_by = "level by" if aircraft.on_route else "level abeam"
            fix = WAYPOINTS.get(value[1], value[1])
            clearance_parts.extend(
                [
                    "expect flight level",
                    str(value[2]),
                    level_by,
                    fix,
                    f"{direction} now flight level",
                    str(int(value[0])),
                ]
            )

        case "change_altitude_to":
            assert isinstance(value, int)
            # Altitude is in feet, aircraft.fl is in flight levels (hundreds of feet)
            direction = "climb" if indicated_altitude_to_pressure_altitude(value, QNE) > fl else "descend"
            clearance_parts.extend([direction, "to altitude", f"{int(round_nearest(value, 500))} feet"])

        # lateral actions: "route_direct_to", "change_heading_to", "change_heading_by", "maintain_current_heading",
        #                  "change_cas_to", "change_mach_to"
        case "change_heading_to":
            assert isinstance(value, int)
            # Values come from HMI as floats - change to int before formatting.
            new_heading = f"{int(value):03d} degrees"
            clearance_parts.extend(["fly heading", new_heading])

        case "maintain_current_heading":
            clearance_parts.append("continue present heading")

        case "change_heading_by":
            assert isinstance(value, int)
            turn_direction = "right" if value > 0 else "left"
            turn_amount = f"{abs(value)} degrees"
            clearance_parts.extend(["turn", turn_direction, turn_amount])

        case "route_direct_to":
            clearance_parts.extend(route_direct_phraseology(value, aircraft.cleared_instructions.on_route))

        case "route_direct_to,hold_at_fix":
            assert isinstance(value, HoldParameters)
            minutes = f"{value.outbound_time_s / 60.0:g}"
            clearance_parts.extend(
                ["hold at", value.fix, value.turn_direction, "hand", "outbound time", minutes, "minutes"]
            )

        case "change_cas_to":
            clearance_parts.extend(["fly speed", str(value), "knots"])

        case "change_mach_to":
            # Future phonetic clearance example: 0.74 -> "decimal seven four"
            clearance_parts.extend(["fly speed mach", str(value)])

        # outcomm action: "outcomm"
        case "outcomm":
            clearance_parts.append("contact next frequency")

        case "using_speed_limit":
            if value:
                clearance_parts.append("obeying speed limit")
            else:
                return ClearanceAndResponse(
                    clearance=f"{callsign} no ATC speed restriction",
                    pilot_response=f"no speed restriction {callsign}",
                )

        case "set_squawk":
            return ClearanceAndResponse(
                clearance=f"{callsign}, set squawk {value!s}",
                pilot_response=f"Squawking {value!s}, {callsign}",
            )

        case "squawk_ident":
            return ClearanceAndResponse(
                clearance=f"{callsign}, squawk ident",
                pilot_response=f"Squawking ident, {callsign}",
            )
        case "change_heading_to_by_direction":
            assert isinstance(value, tuple)
            return ClearanceAndResponse(
                clearance=f"{callsign}, turn {value[1]} heading {value[0]}",
                pilot_response=f"Turning {value[1]} heading {value[0]}, {callsign}",
            )

        case "message":
            return ClearanceAndResponse(clearance=str(value), pilot_response="")

        # other actions not yet modelled. in theory, this should never be hit if the case statements above capture all
        # possible valid actions because the Action() class should prevent invalid actions from being created
        case _:
            logger.warning(
                f"Aircraft {callsign} issued unavailable action: {action!s}",
                stacklevel=2,
            )
            clearance_parts.extend([action_kind, str(value)])

    clearance = " ".join([callsign, *clearance_parts])
    pilot_response = " ".join([*clearance_parts, callsign])

    return ClearanceAndResponse(clearance=clearance, pilot_response=pilot_response)


def voice_phraseology(action: Action, environment: Environment) -> ClearanceAndResponse:
    """
    Generate the spoken form of the clearance and read-back that text_phraseology gives for an action

    Numbers and callsigns are read out with the phonetic spellings in `phonetic`, following the UK CAA
    Radiotelephony Manual (CAP 413).
    """
    callsign: str = action.callsign
    action_kind: str = action.kind
    value: ActionValueType = action.value

    aircraft = aircraft_for_clearance(callsign, environment)

    fl = aircraft.fl
    cleared_fl = aircraft.cleared_fl

    clearance_parts: list[str] = []

    match action_kind:
        # vertical actions: "change_flight_level_to", "change_flight_level_by", "change_vertical_speed_to",
        #                   "descend_when_ready,level_by_fix", "descend_now,level_by_fix"
        case "change_flight_level_to":
            assert isinstance(value, int)
            direction = "climb" if value > fl else DESCEND_PHRASEOLOGY
            # Aircraft flight level stored as a float - change to int
            clearance_parts.extend([direction, "flight level", flight_level_phraseology(int(value))])

        # case "change_flight_level_by":
        # Possibly doesn't exist as a required action/clearance
        # clearance_parts.extend(["change flight level by", str(value)])

        case "change_vertical_speed_to":
            assert isinstance(value, int)
            direction = "climb" if cleared_fl > fl else DESCEND_PHRASEOLOGY
            clearance_parts.extend([direction, "at", spell_phonetically(str(abs(value))), "feet per minute"])

        case "descend_when_ready,level_by_fix" | "descend_now,level_by_fix":
            assert isinstance(value, tuple)
            when_ready = "when ready " if action_kind.startswith("descend_when_ready") else ""
            level_by = "level by" if aircraft.on_route else "level abeam"
            fix = WAYPOINTS.get(value[1], value[1])
            clearance_parts.extend(
                [
                    f"{when_ready}{DESCEND_PHRASEOLOGY} flight level",
                    flight_level_phraseology(value[0]),
                    level_by,
                    fix,
                ]
            )

        case "change_altitude_to":
            assert isinstance(value, int)
            # Altitude is in feet, aircraft.fl is in flight levels (hundreds of feet)
            direction = "climb" if indicated_altitude_to_pressure_altitude(value, QNE) > fl else DESCEND_PHRASEOLOGY
            clearance_parts.extend(
                [
                    direction,
                    "to altitude",
                    altitude_phraseology(int(value)),
                    "feet",
                ]
            )

        # lateral actions: "route_direct_to", "change_heading_to", "change_heading_by", "maintain_current_heading",
        #                  "change_cas_to", "change_mach_to"
        case "change_heading_to":
            assert isinstance(value, int)
            clearance_parts.extend(
                ["turn", shortest_heading_direction(aircraft.heading, value), "heading", heading_phraseology(value)]
            )

        case "maintain_current_heading":
            clearance_parts.append("continue present heading")

        case "change_heading_by":
            assert isinstance(value, int)
            turn_direction = "right" if value > 0 else "left"
            turn_amount = f"{abs(value)}"
            clearance_parts.extend(["turn", turn_direction, spell_phonetically(turn_amount), "degrees"])

        case "route_direct_to":
            clearance_parts.extend(route_direct_phraseology(value, aircraft.cleared_instructions.on_route))

        case "route_direct_to,hold_at_fix":
            assert isinstance(value, HoldParameters)
            minutes = f"{value.outbound_time_s / 60.0:g}"
            clearance_parts.extend(
                ["hold at", value.fix, value.turn_direction, "hand", "outbound time", minutes, "minutes"]
            )

        case "change_cas_to":
            clearance_parts.extend(["speed", spell_phonetically(str(value)), "knots"])

        case "change_mach_to":
            clearance_parts.extend(["speed mach", spell_phonetically(str(value))])

        case "using_speed_limit":
            if value:
                return ClearanceAndResponse(
                    clearance=f"{beautify_callsign(callsign)} apply speed restrictions",
                    pilot_response=f"applying speed restrictions {beautify_callsign(callsign)}",
                )
            # Compliant phraseology with CAP413, paragraph 6.3.
            return ClearanceAndResponse(
                clearance=f"{beautify_callsign(callsign)} no a t c speed restriction",
                pilot_response=f"no speed restriction {beautify_callsign(callsign)}",
            )

        case "change_heading_to_by_direction":
            assert isinstance(value, tuple)
            heading, turn_direction = value[0], value[1]
            if turn_direction == "shortest":
                turn_direction = shortest_heading_direction(aircraft.heading, heading)
            clearance_parts.extend(["turn", turn_direction, "heading", heading_phraseology(heading)])

        # outcomm action: "outcomm"
        case "outcomm":
            next_sector = environment.next_sector_of_aircraft(callsign)

            if next_sector in frequencies:
                frequency_value = frequencies[next_sector][1]
                frequency_callsign = frequencies[next_sector][0]

                if frequency_value[-2:] == "00":
                    clearance_parts.extend(
                        ["contact", frequency_callsign, spell_phonetically(frequency_value[0:5])],
                    )
                else:
                    clearance_parts.extend(["contact", frequency_callsign, spell_phonetically(frequency_value)])

            else:
                clearance_parts.append("contact next frequency")

        case "expect_level_by_fix,climb" | "expect_level_by_fix,descend":
            assert isinstance(value, tuple)
            assert len(value) == 3
            direction = "climb" if action_kind.endswith("climb") else DESCEND_PHRASEOLOGY
            level_by = "level by" if aircraft.on_route else "level abeam"
            fix = WAYPOINTS.get(value[1], value[1])
            clearance_parts.extend(
                [
                    "expect flight level",
                    flight_level_phraseology(value[2]),
                    level_by,
                    fix,
                    f"{direction} now flight level",
                    flight_level_phraseology(value[0]),
                ]
            )

        case "set_squawk":
            assert isinstance(value, int)
            # CAP 413 read-back is the code and callsign only
            code = squawk_phraseology(value)
            return ClearanceAndResponse(
                clearance=f"{beautify_callsign(callsign)} squawk {code}",
                pilot_response=f"{code} {beautify_callsign(callsign)}",
            )

        case "squawk_ident":
            clearance_parts.append("squawk ident")

        case "message":
            return ClearanceAndResponse(clearance=str(value), pilot_response="")

        # other actions not yet modelled. in theory, this should never be hit if the case statements above capture all
        # possible valid actions because the Action() class should prevent invalid actions from being created
        case _:
            logger.warning(
                f"Aircraft {callsign} issued unavailable action: {action!s}",
                stacklevel=2,
            )
            clearance_parts.extend([action_kind, str(value)])

    clearance = " ".join([beautify_callsign(callsign), *clearance_parts])
    pilot_response = " ".join([*clearance_parts, beautify_callsign(callsign)])

    return ClearanceAndResponse(clearance=clearance, pilot_response=pilot_response)


def add_phraseology(action: Action, environment: Environment) -> Action:
    action.voice_representation = voice_phraseology(action, environment)
    action.text_representation = text_phraseology(action, environment)
    return action
