"""How to say names that the voice's English rules get wrong, in the letters Kokoro knows (IPA).

espeak reads "Joulupukki" as "JOO-luh-pucky" and "Brno" as "B R N O".  Each name here is put
into a sentence as a stand-in word that espeak always reads the same way; then the right
sounds take its place, so the rest of the sentence stays as espeak wrote it.
"""
from __future__ import annotations

import re
import unicodedata

STAND_IN = "Zebzob"

SOUNDS = {
    # who brings the presents
    "Agios Vasilis": "ˈaɪoʊs vɑːsˈiːlɪs", "Babbo Natale": "bˈɑːboʊ nɑːtˈɑːleɪ", "Christkind": "kɹˈɪstkɪnt",
    "Ded Moroz": "dˈɛd məɹˈoʊz", "Dzmer Pap": "dəzmˈɛɹ pˈɑːp", "Enfant Jesus": "ɑːnfˈɑːn ʒeɪzˈuː",
    "Jezisek": "jˈɛʒɪʃˌɛk", "Jezisko": "jˈɛʒɪʃkˌoʊ", "Jezuska": "jˈeɪzuːʃkˌɑː", "Joulupukki": "jˈoʊluːpˌʊki",
    "Julemanden": "jˈuːləmˌænən", "Julenissen": "jˈuːlənˌɪsən", "Jultomten": "jˈuːltˌɑːmtən",
    "Kanakaloka": "kɑːnˌɑːkɑːlˈoʊkɑː", "Kerstman": "kˈɛɹstmˌɑːn", "La Befana": "lɑː beɪfˈɑːnɑː",
    "Mikulas": "mˈɪkuːlˌɑːʃ", "Nino Dios": "nˈiːnjoʊ diːˈoʊs", "Noel Baba": "noʊˈɛl bɑːbˈɑː",
    "Pai Natal": "pˈaɪ nɑːtˈɑːl", "Papa Noel": "pɑːpˈɑː noʊˈɛl", "Papai Noel": "pɑːpˈaɪ noʊˈɛl",
    "Pere Noel": "pˈɛɹ noʊˈɛl", "Samichlaus": "sˈæmɪklˌaʊs", "Sinterklaas": "sˈɪntɚklˌɑːs",
    "Sviatyi Mykolai": "svjɑːtˈiː mˌɪkoʊlˈaɪ", "Swiety Mikolaj": "ʃfjˈɛnti mɪkˈoʊlaɪ", "Tovlis Babua": "tˈoʊvlɪs bˈɑːbuːˌɑː",
    "Viejito Pascuero": "vjeɪhˈiːtoʊ pɑːskwˈɛɹoʊ", "Weihnachtsmann": "vˈaɪnɑːktsmˌɑːn",
    # places
    "Abuja": "əbˈuːdʒə", "Antananarivo": "ˌæntənˌænəɹˈiːvoʊ", "Apia": "ɑːpˈiːə", "Arequipa": "ˌɑːɹeɪkˈiːpə",
    "Brno": "bˈɜːnoʊ", "Busan": "bˈuːsɑːn", "Chisinau": "kˌiːʃɪnˈaʊ", "Cuenca": "kwˈɛŋkə", "Cusco": "kˈuːskoʊ",
    "Da Nang": "dˌɑː nˈæŋ", "Dnipro": "dniːpɹˈoʊ", "Dushanbe": "duːʃˈɑːnbeɪ", "Gdansk": "ɡədˈænsk",
    "Ho Chi Minh": "hˌoʊ tʃˌiː mˈɪn", "Huế": "hwˈeɪ", "Iasi": "jˈɑːʃ", "Kaohsiung": "kˌaʊʃˈʊŋ", "Krakow": "kɹˈækaʊ",
    "Kumasi": "kuːmˈɑːsi", "Kyoto": "kiˈoʊtoʊ", "Ljubljana": "lˌuːbliːˈɑːnə", "Lodz": "wˈuːdʒ", "Lviv": "ləvˈiːv",
    "Lyon": "liːˈoʊn", "Malé": "mˈɑːleɪ", "Maputo": "məpˈuːtoʊ", "Mwanza": "mwˈɑːnzə", "Nagoya": "nəɡˈɔɪə",
    "Ndola": "əndˈoʊlə", "Nouakchott": "nwˈɑːkʃɑːt", "Nuremberg": "nˈʊɹəmbˌɜːɡ", "Oaxaca": "wəhˈɑːkə",
    "Phnom Penh": "pənˌɑːm pˈɛn", "Plzen": "pˈɪlzən", "Pune": "pˈuːneɪ", "Reykjavik": "ɹˈeɪkjəvˌiːk",
    "Rovaniemi": "ɹˈoʊvənjˌɛmi", "Santa Fe": "sˌæntə fˈeɪ", "Skopje": "skˈoʊpjeɪ", "Tbilisi": "təblˈiːsi",
    "Tegucigalpa": "təɡˌuːsɪɡˈælpə", "Timbuktu": "tˌɪmbʌktˈuː", "Trujillo": "tɹuːhˈiːoʊ", "Ushuaia": "uːswˈaɪə",
    "Wroclaw": "vɹˈɔːtswɑːf", "Xi'an": "ʃiːˈɑːn", "Yaounde": "jaʊndˈeɪ", "Zurich": "zˈʊɹɪk",
}


def _plain(name: str) -> str:
    """Without accents: "Kraków" is found as "Krakow"."""
    text = "".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c))
    return text.translate({0x142: "l", 0x141: "L", 0x111: "d", 0x110: "D", 0x2019: "'", 0x2018: "'"})


# Without its accents a name must stay apart from an English word: Hue, Male.
_EXACT = {name: sounds for name, sounds in SOUNDS.items() if _plain(name) != name}
_PLAIN = {name: sounds for name, sounds in SOUNDS.items() if name not in _EXACT}


def _find(text: str) -> list[tuple[int, int, str]]:
    """[(start, end, sounds)] of the names in ``text``, from left to right."""
    text = unicodedata.normalize("NFC", text)
    letters = _plain(text)
    found = []
    for names, where in ((_EXACT, text), (_PLAIN, letters if len(letters) == len(text) else text)):
        pattern = r"(?<!\w)(%s)(?!\w)" % "|".join(sorted(map(re.escape, names), key=len, reverse=True))
        found += [(m.start(), m.end(), names[m.group(1)]) for m in re.finditer(pattern, where)]
    return sorted(found)


def phonemes(text: str, phonemize) -> str | None:
    """The sounds of ``text`` with the names above said right, or None when it has none of them.
    ``phonemize`` turns a text into sounds."""
    text = unicodedata.normalize("NFC", text)
    found = _find(text)
    if not found:
        return None
    parts, at = [], 0
    for start, end, _sounds in found:
        parts += [text[at:start], STAND_IN]
        at = end
    said, stand_in = phonemize("".join(parts) + text[at:]), phonemize(STAND_IN)
    if not stand_in or said.count(stand_in) != len(found):
        return None
    pieces = said.split(stand_in)
    return pieces[0] + "".join(sounds + piece for (_s, _e, sounds), piece in zip(found, pieces[1:]))
