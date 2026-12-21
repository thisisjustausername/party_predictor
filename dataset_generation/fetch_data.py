'''
Fetch plenary protocols form the Bundestag and extract speeches from them. Save them then to a JSON file.
'''
# TODO: remove words containing ...

import json
import os
import xml.etree.ElementTree as ET

import requests
from aiohttp.web import Response
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.environ.get('API_KEY')


def fetch_url(ressource: str, ident: str | None = None) -> Response | None:
    '''
    Fetches a URL from the Bundestag API

    Args:
        ressource (str): The API resource to fetch
        ident (str | None): The identifier for the specific resource

    Returns:
        Response | None: The API response or None if the request failed
    '''
    url = f'https://search.dip.bundestag.de/api/v1/{ressource}' + (f'/{ident}' if ident else '')
    headers = {
        'Authorization': f'ApiKey {API_KEY}',
    }

    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        response.raise_for_status()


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
            'party': speaker.findtext('name/fraktion'),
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


def find_protocols(res: Response) -> list:
    '''
    Finds some plenary protocols in the Bundestag API response and clean them to extract the speeches

    Args:
        res (Response): response from Bundestag API
    Returns:
        list: list of plenary speeches
    '''
    xml_docs = []
    for i in res['documents']:
        if i['dokumentart'] != 'Plenarprotokoll' or 'xml_url' not in i['fundstelle']:
            continue
        xml_docs.append(i['fundstelle']['xml_url'])

    sps = []
    for xml_doc in xml_docs:
        result = requests.get(xml_doc)
        speeches = speech_extraction(ET.fromstring(result.content))
        sps.extend(speeches)
    return sps


if __name__ == '__main__':
    ressource = 'plenarprotokoll'
    # ident = '325539'
    ident = None
    res = fetch_url(ressource, ident)
    if res is None:
        raise ValueError('No response from API')
    result = find_protocols(res)
    print(len(result))

    with open('datasets/protocols_speeches.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
