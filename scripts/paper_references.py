"""Verify bibliographic records against Crossref, keeping a reusable source manifest."""
import concurrent.futures
import json
from pathlib import Path
from urllib.request import Request, urlopen

OUT = Path(__file__).resolve().parents[1] / 'output/paper'
DOIS = [
 ('wolpaw','10.1016/S1388-2457(02)00057-3'),
 ('erd','10.1016/S1388-2457(99)00141-8'),
 ('lotte','10.1088/1741-2552/aab2f2'),
 ('competition','10.3389/fnins.2012.00055'),
 ('bci2000','10.1109/TBME.2004.827072'),
 ('physiobank','10.1161/01.CIR.101.23.e215'),
 ('csp','10.1109/86.895946'),
 ('spatial','10.1109/MSP.2008.4408441'),
 ('fbcsp','10.3389/fnins.2012.00039'),
 ('riemann','10.1109/TBME.2011.2172210'),
 ('eegnet','10.1088/1741-2552/aace8c'),
 ('deepconv','10.1002/hbm.23730'),
 ('atcnet','10.1109/TII.2022.3197419'),
 ('conformer','10.1109/TNSRE.2022.3230250'),
 ('daubechies','10.1002/cpa.3160410705'),
 ('mallat','10.1109/34.192463'),
 ('pywavelets','10.21105/joss.01237'),
 ('filter','10.1016/j.jneumeth.2014.08.002'),
 ('mne','10.3389/fnins.2013.00267'),
 ('scipy','10.1038/s41592-019-0686-2'),
 ('numpy','10.1038/s41586-020-2649-2'),
 ('matplotlib','10.1109/MCSE.2007.55'),
 ('moabb','10.1088/1741-2552/aadea0'),
 ('smalln','10.1016/j.neuroimage.2017.06.061'),
 ('rules','10.1016/j.neuroimage.2019.02.057'),
 ('physionet2026','10.1038/s44360-026-00096-z'),
]

def fetch(pair):
    key, doi = pair
    path = OUT / 'reference_metadata' / (key + '.json')
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))['DOI'].lower() == doi.lower():
        data = json.loads(path.read_text(encoding='utf-8'))
    else:
        request = Request('https://api.crossref.org/works/' + doi,
                          headers={'User-Agent': 'NeuroRun-Research-Paper/1.0'})
        with urlopen(request, timeout=35) as response:
            data = json.load(response)['message']
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'key': key, 'doi': data['DOI'], 'title': data['title'][0],
            'authors': data.get('author', []),
            'venue': data.get('container-title', [''])[0],
            'year': data.get('published', data.get('issued'))['date-parts'][0][0],
            'volume': data.get('volume',''), 'issue': data.get('issue',''),
            'pages': data.get('page', data.get('article-number','')),
            'url': 'https://doi.org/' + data['DOI'],
            'verified_via': 'Crossref publisher-deposited metadata'}

if __name__ == '__main__':
    (OUT / 'reference_metadata').mkdir(parents=True, exist_ok=True)
    results, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {pool.submit(fetch, p):p for p in DOIS}
        for task in concurrent.futures.as_completed(tasks):
            try:
                item = task.result()
                results.append(item)
                print(item['key'], item['year'], item['title'], flush=True)
            except Exception as exc:
                errors.append({'entry': tasks[task], 'error': str(exc)})
    (OUT / 'verified_doi_references.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print('ERRORS', json.dumps(errors), flush=True)
