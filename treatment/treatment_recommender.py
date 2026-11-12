"""Conservative crop disease treatment recommendation engine.

Usage:
  python treatment_recommender.py --data crop_disease_treatment_dataset_enhanced.json --disease "Tomato___Early_blight"
  python treatment_recommender.py --data crop_disease_treatment_dataset_enhanced.json --disease "Rice blast" --crop Rice

Important: this prototype does NOT provide verified pesticide products or doses. It intentionally
returns source/status metadata and general non-chemical guidance while chemical details are unverified.
"""
import argparse, json, re, difflib
from pathlib import Path

def norm(value):
    value = str(value or '').strip().lower()
    value = value.replace('___', ' ').replace('_', ' ').replace('-', ' ')
    value = re.sub(r'[^a-z0-9 ]+', ' ', value)
    return re.sub(r'\s+', ' ', value).strip()

def load_dataset(path):
    with open(path, 'r', encoding='utf-8') as f:
        obj = json.load(f)
    return obj, obj.get('records', [])

def find_records(records, disease_query, crop_query=None):
    dq, cq = norm(disease_query), norm(crop_query) if crop_query else None
    # Exact class-label queries should resolve to that exact class, not every crop sharing a disease name.
    exact_class = [r for r in records if norm(r.get('class_label')) == dq]
    if exact_class:
        return [r for r in exact_class if not cq or norm(r.get('crop')) == cq]
    found=[]
    for r in records:
        d=norm(r.get('disease'))
        crop=norm(r.get('crop'))
        if d == dq or (d and d in dq):
            if cq and crop != cq: continue
            found.append(r)
    if not found:
        candidates=[]
        for r in records:
            if str(r.get('disease','')).strip().lower()=='healthy': continue
            if crop_query and norm(r.get('crop')) != norm(crop_query): continue
            candidates.append((r, norm(r.get('disease'))))
        close=difflib.get_close_matches(dq, [x[1] for x in candidates], n=3, cutoff=0.55)
        for r,d in candidates:
            if d in close: found.append(r)
    return found

def build_advisory(r):
    return {
      'crop': r.get('crop'),
      'disease': r.get('disease'),
      'class_label': r.get('class_label'),
      'record_status': r.get('record_status'),
      'region_scope': r.get('region_scope'),
      'symptoms_from_dataset': r.get('symptoms'),

      'general_nonchemical_guidance': {
          'text': r.get('general_nonchemical_guidance'),
          'status': 'Source-listed guidance; local applicability and expert review pending'
      },

      'prevention_from_original_record': {
          'text': r.get('preventive_measures'),
          'status': 'Original dataset content; individual recommendations not independently verified'
      },

      'chemical_treatment': {
          'text': 'No verified chemical recommendation is available for this record.',
          'status': 'Not verified',
          'instruction': (
              'Do not use legacy chemical_cure text as a current recommendation. '
              'Confirm crop, disease, product registration, current label directions, '
              'PPE, pre-harvest interval and re-entry interval with an appropriate '
              'Indian agricultural extension expert.'
          )
      },

      'biological_treatment': {
          'text': r.get('biological_options'),
          'status': 'Not verified for this record; consult crop-specific extension guidance'
      },

      'sources': [
          {'source_id': sid.strip(), 'url': url.strip()}
          for sid, url in zip(
              str(r.get('source_ids') or '').split(';'),
              str(r.get('source_urls') or '').split('|')
          )
          if sid.strip() and url.strip()
      ],

      'expert_review_required': True,

      'warning': (
          'This is an advisory prototype, not a confirmed field diagnosis. '
          'Source-listed practices have not all been independently verified for '
          'local conditions. Do not treat unverified chemical, biological, or '
          'prevention text as an approved prescription. Seek confirmation from '
          'a local KVK, agricultural extension officer, or plant pathologist.'
      )
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', default='crop_disease_treatment_dataset_enhanced.json')
    ap.add_argument('--disease', required=True)
    ap.add_argument('--crop', default=None)
    args=ap.parse_args()
    obj, records=load_dataset(args.data)
    matches=find_records(records,args.disease,args.crop)
    if not matches:
        print(json.dumps({'match_found':False,'message':'No confident disease record found. Check spelling, provide crop name, or consult an agricultural expert.','dataset_unique_diseases':obj.get('metadata',{}).get('unique_disease_names_excluding_healthy_including_candidates')},indent=2,ensure_ascii=False))
        raise SystemExit(2)
    print(json.dumps({'match_found':True,'matches':[build_advisory(r) for r in matches]},indent=2,ensure_ascii=False))

if __name__ == '__main__': main()
