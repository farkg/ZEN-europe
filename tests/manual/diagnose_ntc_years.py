"""Read-only year comparison; save WITH diagnose_ntc_query_areas.py in tests/manual.

Spyder: %run .../diagnose_ntc_years.py --years 2017 2019 2021 2023 2025
Direct API probes only; no ZEN reader or cache writes, no production changes.
"""
import argparse
from datetime import datetime
from importlib.metadata import version
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose_ntc_query_areas as diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', nargs='+', type=int, default=[2017,2019,2021,2023,2025])
    parser.add_argument('--products', nargs='+', choices=['monthahead','yearahead'],
                        default=['monthahead','yearahead'])
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    if not (repo/'zen_europe').is_dir():
        raise RuntimeError('Save both diagnostic scripts under tests/manual/.')
    output = repo/'data/created_models/infrastructure_edge_tests'/datetime.now().strftime('NTC_year_comparison_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    token = diagnostic.clean_token(diagnostic.os.environ.get('ENTSOE_API_KEY',''))
    if not token:
        token = diagnostic.clean_token(diagnostic.getpass('ENTSO-E API token: '))
    if not token:
        raise RuntimeError('No token supplied')
    client = diagnostic.EntsoeRawClient(api_key=token, timeout=30)
    del token
    pairs = [('DE','NL'),('DE_AT_LU','NL'),('DE_LU','NL'),('NL','DE_LU'),
             ('DK','DE'),('DK_1','DE_LU'),('DK_2','DE_LU'),
             ('DK_1','DE_AT_LU'),('DK_2','DE_AT_LU'),
             ('DK','SE'),('DK_1','SE_3'),('DK_2','SE_4'),
             ('DK','NO'),('DK_1','NO_2'),('CH','FR')]
    rows=[]
    previous=logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    print('Results:',output,flush=True)
    try:
        for year in args.years:
            diagnostic.YEAR=year
            start=diagnostic.pd.Timestamp(year=year,month=1,day=1,tz='Europe/Brussels')
            end=diagnostic.pd.Timestamp(year=year+1,month=1,day=1,tz='Europe/Brussels')
            for product in args.products:
                for a,b in pairs:
                    row=diagnostic.run_query(client,product,a,b,start,end)
                    rows.append(row)
                    diagnostic.pd.DataFrame(rows).to_csv(output/'query_comparison.csv',index=False)
                    print(year,product,a,'->',b,row['status'],'max_MW=',row['maximum_mw'],flush=True)
                    if row['status']=='authentication_failed':
                        raise RuntimeError('Authentication failed; stopped without printing request URL.')
    finally:
        logging.disable(previous)
        (output/'diagnostic_notes.txt').write_text(
            f'entsoe-py: {version("entsoe-py")}\nYears requested: {args.years}\n'
            f'Products requested: {args.products}\n'
            'Probe pairs are not a complete border-to-zone mapping. Old/new zones are probed for comparison; an inactive zone returning no data is not an error.\n'
            'Do not aggregate overlapping DE_AT_LU and DE_LU series. In particular 2018 requires separate dated scopes; it is not in the default years.\n'
            'No production code/cache changed. No data and numeric zero remain distinct.\n',encoding='utf-8')
    print('Completed. Inspect query_comparison.csv; missing-data statuses are observations, not a failed topology test.')

if __name__=='__main__': main()
