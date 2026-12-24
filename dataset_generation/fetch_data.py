'''
Fetch plenary protocols form the Bundestag and extract speeches from them. Save them then to a JSON file.
'''
# TODO: remove words containing ...

import json
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get('API_KEY')


# legislative periods to fetch, XML protocols only exist from 18 on
wahlperioden: list[int] = list(range(18, 22))
# parallel XML downloads
download_workers: int = 4

# spellings used in the protocols -> spelling used in params.ner_labels (whitespace is already normalized)
party_aliases: dict[str, str] = {
    'BÜNDNIS 90/DIE GRÜNEN': 'BÜNDNIS\xa090/DIE GRÜNEN',
    'DIE LINKE': 'Die Linke',
    'SPDSPD': 'SPD',
    'Fraktionslos': 'fraktionslos',
}


def get_with_retry(url: str, params: dict | None = None, headers: dict | None = None, attempts: int = 4) -> requests.Response:
    """
    Send a GET request and retry it with increasing delays if it fails.

    Args:
        url (str): URL to request.
        params (dict | None): Query parameters. Defaults to None.
        headers (dict | None): Request headers. Defaults to None.
        attempts (int): Maximum number of attempts. Defaults to 4.
    Returns:
        requests.Response: Successful response.
    """
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=60)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise ValueError('attempts must be at least 1')


def fetch_url(ressource: str, ident: str | None = None, params: dict | None = None) -> dict:
    """
    Fetch a resource from the Bundestag API.

    Args:
        ressource (str): API resource to fetch.
        ident (str | None): Identifier of a specific document. Defaults to None.
        params (dict | None): Query parameters. Defaults to None.
    Returns:
        dict: Decoded JSON response.
    """
    url = f'https://search.dip.bundestag.de/api/v1/{ressource}' + (f'/{ident}' if ident else '')
    return get_with_retry(url, params=params, headers={'Authorization': f'ApiKey {API_KEY}'}).json()


def fetch_all_protocols(wahlperiode: int) -> list[dict]:
    """
    Fetch the metadata of all Bundestag plenary protocols of a legislative period.

    Args:
        wahlperiode (int): Legislative period to fetch.
    Returns:
        list[dict]: Metadata of every protocol.
    """
    params = {'f.wahlperiode': wahlperiode, 'f.zuordnung': 'BT'}
    documents = []
    cursor = None
    while True:
        res = fetch_url('plenarprotokoll', params=params | ({'cursor': cursor} if cursor else {}))
        documents.extend(res['documents'])
        # the API repeats the cursor once all documents are delivered
        if res['cursor'] == cursor:
            break
        cursor = res['cursor']
    if len(documents) != res['numFound']:
        raise ValueError(f'Expected {res["numFound"]} protocols for WP {wahlperiode}, got {len(documents)}')
    return documents


def normalize_party(party: str | None) -> str | None:
    """
    Map the spellings of a party name to the one used in the class labels.

    Args:
        party (str | None): Party name as written in the protocol.
    Returns:
        str | None: Normalized party name or None if there is none.
    """
    if party is None:
        return None
    party = ' '.join(party.split())
    return party_aliases.get(party, party)


def clean_protocol(protocol: dict) -> list:
    '''
    Cleans a Bundestag plenary protocol

    Args:
        protocol (str): text of protocol to clean
    Returns:
        list: list of unprocessed speeches
    '''
    speaks = protocol['dbtplenarprotokoll']['sitzungsverlauf']['tagesordnungspunkt']
    speaks = [i['rede'] for i in speaks if 'rede' in i]
    return speaks


def parse_speaker(protocol: ET.Element) -> dict | None:
    '''
    Parses the speaker information from a Bundestag plenary protocol.

    Args:
        protocol (ET.Element): protocol to parse
    Returns:
        dict | None: dictionary containing speaker information or None if the speaker is not found
    '''
    speaker = protocol.find('redner')
    if speaker is None:
        return None
    return {
            'surname': speaker.findtext('name/nachname'),
            'first_name': speaker.findtext('name/vorname'),
            'party': normalize_party(speaker.findtext('name/fraktion')),
            'id': speaker.get('id'),
    }

def speech_extraction(root: ET.Element) -> list[dict[str, dict[str, str | None]] | str]:
    '''
    Extracts speeches from a Bundestag plenary protocol

    Args:
        root (ET.Element): root element of the protocol
    Returns:
        list[dict[str, dict[str, str | None]] | str]: list of speeches with talker information and speech text
    '''
    speeches = []
    record_of_proceedings = root.find('sitzungsverlauf')
    if record_of_proceedings is None:
        return speeches
    for speech in record_of_proceedings.iter('rede'):
        talker = None
        is_main = False
        text = ''
        for elem in speech:
            if elem.tag == 'p' and elem.get('klasse') == 'redner':
                speaker = parse_speaker(elem)
                if talker is None:
                    talker = speaker
                is_main = speaker is not None and talker is not None and speaker['id'] == talker['id']
                continue
            if elem.tag == 'name':
                is_main = False
                continue
            if elem.tag == 'p' and is_main:
                paragraph = ' '.join(''.join(elem.itertext()).split())
                text += (' ' if elem.get('klasse') == 'O' else '\n') + paragraph
        if talker is not None and (t := text.strip()):
            speeches.append({'talker': talker, 'speech': t})
    return speeches


def fetch_speeches(document: dict) -> list[dict]:
    """
    Download the XML of a protocol and extract its speeches.

    Args:
        document (dict): Metadata of the protocol from the API.
    Returns:
        list[dict]: Speeches with talker, text, legislative period, date and protocol number.
    """
    response = get_with_retry(document['fundstelle']['xml_url'])
    origin = {
        'wahlperiode': document['wahlperiode'],
        'date': document['datum'],
        'protocol': document['dokumentnummer'],
    }
    return [speech | origin for speech in speech_extraction(ET.fromstring(response.content))]


def find_protocols(documents: list[dict]) -> list[dict]:
    """
    Extract the speeches of all plenary protocols that are available as XML.

    Args:
        documents (list[dict]): Metadata of the protocols from the API.
    Returns:
        list[dict]: Speeches of all protocols.
    """
    available = [i for i in documents if i['dokumentart'] == 'Plenarprotokoll' and 'xml_url' in i['fundstelle']]
    print(f'{len(available)} of {len(documents)} protocols available as XML')

    speeches = []
    failed = []
    with ThreadPoolExecutor(download_workers) as pool:
        futures = [(i['dokumentnummer'], pool.submit(fetch_speeches, i)) for i in available]
        for number, future in futures:
            try:
                result = future.result()
            except (requests.RequestException, ET.ParseError) as error:
                failed.append(f'{number}: {error}')
                continue
            if not result:
                print(f'No speeches found in protocol {number}')
            speeches.extend(result)
    if failed:
        print(f'{len(failed)} protocols failed:', *failed, sep='\n')
    return speeches


if __name__ == '__main__':
    documents = [document for wahlperiode in wahlperioden for document in fetch_all_protocols(wahlperiode)]
    result = find_protocols(documents)
    print(len(result))

    with open('datasets/protocols_speeches.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
