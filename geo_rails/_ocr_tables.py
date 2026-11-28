"""Static tables for deterministic OCR clue extraction."""

from __future__ import annotations

import re

SCRIPT_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("Cyrillic", ((0x0400, 0x052F),)), ("Hangul", ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF))),
    ("Kana", ((0x3040, 0x30FF), (0x31F0, 0x31FF))), ("CJK", ((0x3400, 0x4DBF), (0x4E00, 0x9FFF))), ("Greek", ((0x0370, 0x03FF),)),
    ("Arabic", ((0x0600, 0x06FF), (0x0750, 0x077F))), ("Hebrew", ((0x0590, 0x05FF),)), ("Thai", ((0x0E00, 0x0E7F),)),
    ("Devanagari", ((0x0900, 0x097F),)), ("Georgian", ((0x10A0, 0x10FF),)), ("Armenian", ((0x0530, 0x058F),)),
)
SCRIPT_PRIORS: dict[str, tuple[tuple[str, float], ...]] = {
    "Cyrillic": (("RU", .35), ("KZ", .2), ("KG", .2), ("TJ", .2), ("UZ", .2), ("UA", .2)), "Hangul": (("KR", .8), ("KP", .3)),
    "Kana": (("JP", .8),), "CJK": (("CN", .45), ("TW", .3), ("JP", .25), ("HK", .2), ("KR", .1)), "Greek": (("GR", .7), ("CY", .3)),
    "Arabic": (("SA", .25), ("EG", .25), ("AE", .25), ("MA", .2), ("DZ", .2), ("TN", .2), ("JO", .15), ("IQ", .15)),
    "Hebrew": (("IL", .8),), "Thai": (("TH", .8),), "Devanagari": (("IN", .5), ("NP", .5)), "Georgian": (("GE", .8),), "Armenian": (("AM", .8),),
}

DIACRITIC_PRIORS: tuple[tuple[str, str, float], ...] = (
    ("PL", "ąćęłńóśźż", .55), ("DE", "ß", .7), ("DE", "äöü", .3), ("AT", "äöü", .15), ("CH", "äöü", .1), ("TR", "ğışİ", .7), ("TR", "çöü", .15),
    ("NO", "æøå", .55), ("DK", "æøå", .55), ("SE", "åäö", .45), ("CZ", "čřšžěůďťň", .6), ("SK", "ĺľô", .6), ("SK", "ä", .2),
    ("RO", "ăâîșț", .7), ("PT", "ãõ", .65), ("PT", "ç", .15), ("ES", "ñ¿¡", .7), ("FR", "éèêëœ", .45), ("FR", "àâçùûîï", .25),
)
TLD_RULES: tuple[tuple[str, str], ...] = (
    (".co.uk", "GB"), (".com.au", "AU"), (".co.nz", "NZ"), (".co.za", "ZA"), (".de", "DE"), (".fr", "FR"), (".jp", "JP"), (".pl", "PL"),
    (".nl", "NL"), (".tr", "TR"), (".kr", "KR"), (".cn", "CN"), (".il", "IL"), (".ru", "RU"), (".es", "ES"), (".it", "IT"), (".pt", "PT"),
    (".ca", "CA"), (".be", "BE"), (".ch", "CH"), (".at", "AT"), (".se", "SE"), (".no", "NO"), (".dk", "DK"), (".cz", "CZ"), (".sk", "SK"),
    (".ro", "RO"), (".gr", "GR"), (".ie", "IE"), (".in", "IN"), (".lk", "LK"), (".uz", "UZ"), (".kz", "KZ"), (".kg", "KG"), (".tj", "TJ"),
    (".uk", "GB"), (".us", "US"),
)
POSTCODE_RULES: tuple[tuple[re.Pattern[str], str | None, tuple[str, ...]], ...] = (
    (re.compile(r"[A-Z]{1,2}\d[A-Z\d]?[ \t]?\d[A-Z]{2}(?![A-Z0-9])"), "GB", ("GB",)),
    (re.compile(r"(?<![A-Z0-9])[A-Z]\d[A-Z][ \t]?\d[A-Z]\d(?![A-Z0-9])"), "CA", ("CA",)),
    (re.compile(r"(?<!\d)\d{4}[ \t]?[A-Z]{2}(?![A-Z0-9])(?![ \t]*\d)"), "NL", ("NL",)),
    (re.compile(r"(?<!\d)\d{3}-\d{4}(?!\d)"), "JP", ("JP",)),
    (re.compile(r"(?<!\d)\d{2}-\d{3}(?!\d)"), "PL", ("PL",)),
    (re.compile(r"(?<![A-Z0-9])\d{5}(?:-\d{4})?(?!\d)"), None, ("US", "DE", "FR")),
)
STREET_RULES: tuple[tuple[str, str], ...] = tuple(
    tuple(item.split("=", 1)) for item in ["Rue=FR", "Avenue=FR", "Boulevard=FR", "Place=FR", "Chemin=FR", "Impasse=FR", "Allée=FR", "Quai=FR", "Straße=DE", "Strasse=DE", "Gasse=DE", "Weg=DE", "Platz=DE", "Allee=DE", "Ring=DE", "Ulica=PL", "Aleja=PL", "Plac=PL", "Osiedle=PL", "Rondo=PL", "Via=IT", "Viale=IT", "Piazza=IT", "Corso=IT", "Largo=IT", "Strada=IT", "Calle=ES", "Avenida=ES", "Plaza=ES", "Paseo=ES", "Camino=ES", "Travesía=ES", "Ronda=ES", "High St=GB", "High Street=GB", "Road=GB", "Lane=GB", "Street=GB", "Crescent=GB", "Parade=GB", "Broadway=GB", "Cadde=TR", "Caddesi=TR", "Sokak=TR", "Sokagi=TR", "Bulvar=TR", "Meydan=TR", "Straat=NL", "Laan=NL", "Plein=NL", "Gracht=NL", "Kade=NL", "Rua=PT", "Praça=PT", "Travessa=PT", "Estrada=PT", "Ulice=CZ", "Náměstí=CZ", "Třída=CZ", "Bulevardul=RO", "Piața=RO", "Calea=RO", "Gatan=SE", "Vägen=SE", "Torget=SE", "Gate=NO", "Veien=NO", "Plass=NO", "Gade=DK", "Vej=DK", "Plads=DK", "улица=RU", "проспект=RU", "переулок=RU", "площадь=RU", "шоссе=RU", "οδός=GR", "πλατεία=GR", "شارع=SA", "طريق=SA", "רחוב=IL", "דרך=IL", "כיכר=IL", "ถนน=TH", "ซอย=TH", "मार्ग=IN", "सड़क=IN", "ქუჩა=GE", "փողոց=AM", "通り=JP", "丁目=JP", "路=CN", "街=CN", "大道=CN", "로=KR", "길=KR"]
)
MIN_TOTAL_DIGITS = {"cn": 10, "il": 9, "kg": 9, "kr": 9, "kz": 11, "lk": 10, "tj": 12, "tr": 10, "uz": 11}
PLATE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "tr": (re.compile(r"(?<!\d)(\d{2})[ \t]+[A-Z]{1,3}[ \t]+\d{2,5}(?![ \t]*[A-Z0-9])"),),
    "kz": (re.compile(r"(?<!\d)\d{3}[ \t]*[A-Z]{3}[ \t]*(\d{2})(?![A-Z0-9])"), re.compile(r"(?<![A-Z0-9])([A-Z])[ \t]+\d{3}[ \t]+[A-Z]{3}(?![A-Z0-9])")),
    "uz": (re.compile(r"(?<!\d)(\d{2})[ \t]*[A-Z][ \t]*\d{3}[ \t]*[A-Z]{2}(?![A-Z0-9])"), re.compile(r"(?<!\d)(\d{2})[ \t]*\d{3}[ \t]*[A-Z]{3}(?![A-Z0-9])")),
    "tj": (re.compile(r"(?<!\d)\d{4}[ \t]*[A-Z]{2}[ \t]*(\d{2})(?![A-Z0-9])"),),
    "kg": (re.compile(r"(?<!\d)(\d{2})[ \t]+\d{3}[ \t]+[A-Z]{2,3}(?![A-Z0-9])"),),
    "lk": (re.compile(r"(?<![A-Z0-9])([A-Z]{2})[ \t]+[A-Z]{2,3}[- \t]?\d{4}(?![A-Z0-9])"),),
}
DIGIT_RUN = re.compile(r"\d[\d \t().-]*\d")
PHONE = re.compile(r"\+?\d[\d \t().-]{6,}\d")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
PLATE_TOKEN = re.compile(r"[A-Z0-9\u4e00-\u9fff\uac00-\ud7a3]+")
