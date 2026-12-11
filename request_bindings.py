"""Conservative literal identities from the current request and source catalogue.

No downloads, model calls, fixed station aliases, parameter rewriting or physics.
Ambiguous name matches are deliberately left unresolved.
"""
import difflib
import re
import unicodedata

_CYRILLIC = dict(zip('абвгдеёжзийклмнопрстуфхцчшщъыьэюя',
    ['a','b','v','g','d','e','e','zh','z','i','i','k','l','m','n','o','p','r','s','t','u','f','kh','ts','ch','sh','shch','','y','','e','yu','ya']))


def normalized_name(value):
    value=''.join(_CYRILLIC.get(c,c) for c in str(value).casefold())
    value=''.join(c for c in unicodedata.normalize('NFKD',value) if not unicodedata.combining(c))
    return ''.join(c for c in value if c.isalnum())


def station_name_matches(query, catalogue, aliases=None):
    labels={}
    for code,row in catalogue.items():
        if not re.fullmatch('[A-Z]{3}',str(code).upper()):continue
        name=row.get('name','') if isinstance(row,dict) else row[0] if isinstance(row,(tuple,list)) and row else ''
        if not isinstance(name,str) or not name:continue
        tokens=[normalized_name(w) for w in re.findall(r'[^\W\d_]+',name.split(',')[0])]
        labels[str(code).upper()]={'name':name,'tokens':{t for t in tokens if len(t)>=5}}
    for code,name in (aliases or {}).items():
        if code.upper() in labels:
            labels[code.upper()]['tokens'].update(normalized_name(w) for w in re.findall(r'[^\W\d_]+',name) if len(w)>=5)
    # A project name is not an observatory reference.
    text=re.sub(r'(?i)\b(?:проект\w*|project)\s+(?:"[^"\n]*"|«[^»]*»|[\w.-]+)',' ',query)
    result=[];seen=set()
    for token in re.findall(r'[^\W\d_]+',text):
        value=normalized_name(token)
        if len(value)<5:continue
        scores=[]
        for code,row in labels.items():
            score=max((difflib.SequenceMatcher(None,value,t).ratio() for t in row['tokens']),default=0)
            if score>=0.90:scores.append((score,code))
        scores.sort(reverse=True)
        if not scores or len(scores)>1 and scores[0][0]-scores[1][0]<0.08:continue
        code=scores[0][1]
        if code in seen:continue
        seen.add(code);result.append({'text':token,'station_code':code,'name':labels[code]['name']})
        if len(result)>=8:break
    return result


def unquoted_folder_prefixes(query):
    """Conservative first literal token after a folder role; never infer a name.

    Quoted multiword names are handled by the existing exact-name check.
    English descriptive words (e.g. 'folder with data') are not labels. In a
    Russian phrase an ASCII identifier is a literal even without quotes.
    """
    found=set()
    for match in re.finditer(r'\b(?P<role>(?i:папк[ауеи]|folder))\s+(?P<label>[\w.-]+)',query):
        before=re.split(r'[.,;!?:\n]',query[:match.start()])[-1]
        after=query[match.end():]
        if re.search(r'\b(?:не|без|кроме|not|without)\b',before,re.I) or re.match(r'\s+(?:не\b|not\b|is\s+not\b)',after,re.I):continue
        name=match['label'];role=match['role'].casefold()
        if not name or name in {'.','..'}:continue
        if name[0].isupper() or any(c.isdigit() or c=='_' for c in name) or role!='folder' and name.isascii():
            found.add(name)
    return found


def folder_has_prefix(key, wanted):
    # Preserve case, while permitting an unquoted multiword name and nested path.
    return any(part==wanted or part.startswith(wanted+' ') for part in key.replace('\\','/').split('/'))
