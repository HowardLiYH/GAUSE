"""Compare the original 32 successes/failures; never inspect the locked 64 or test images."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import frozen_encoder

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'adaptive_modular_gause_stage9a_continuation'
CACHE=ROOT.parents[2]/'.gause-stage9a-cache'


def main():
    frozen_encoder.configure()
    freeze=json.loads((ROOT/'verification/additional_sample_freeze.json').read_text())
    assert freeze['frozen_before_diagnosis']
    assert hashlib.sha256((ROOT/'intake/additional_64_sample.json').read_bytes()).hexdigest()==freeze['sample_sha256']
    original=json.loads((PREVIOUS/'intake/parity_sample.json').read_text())
    outcomes={r['image_id']:r for r in json.loads((PREVIOUS/'results/parity.json').read_text())['images']}
    resize=transforms.Resize(224,interpolation=InterpolationMode.BILINEAR,antialias=True)
    rows=[]
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as z:
        refs={};meta={}
        for r in original:
            raw=z.read(r['path']); assert hashlib.sha256(raw).hexdigest()==r['image_sha256']
            with Image.open(io.BytesIO(raw)) as image:
                width,height=image.size; mode=image.mode; fmt=image.format
                orientation=image.getexif().get(274)
                progressive=bool(image.info.get('progressive') or image.info.get('progression'))
                icc=bool(image.info.get('icc_profile'))
                rgb=image.convert('RGB')
            resized=resize(rgb);rw,rh=resized.size
            expected=(224,int(224*height/width)) if width<height else (int(224*width/height),224)
            assert (rw,rh)==expected
            current=[int(round((rh-224)/2)),int(round((rw-224)/2))]
            historical=[int((rh-224+1)*.5),int((rw-224+1)*.5)]
            key=(r['bucket'],r['label'])
            if key not in refs:
                refs[key]=torch.load(io.BytesIO(z.read(f'train/features/moco_b0/{key[0]}/{key[1]}.pth')),map_location='cpu',weights_only=True)
                meta[key]=json.loads(z.read(f'train/labeled_metadata/{key[0]}/{key[1]}.json'))
            reference=refs[key][r['image_id']]
            assert hashlib.sha256(reference.numpy().tobytes()).hexdigest()==outcomes[r['image_id']]['reference_vector_sha256']
            info=meta[key][r['image_id']]
            assert 'train/'+info['IMG_PATH']==r['path']
            rows.append(dict(image_id=r['image_id'],bucket=r['bucket'],label=r['label'],previous_pass=outcomes[r['image_id']]['passed'],
                             width=width,height=height,aspect_ratio=width/height,mode=mode,format=fmt,
                             exif_orientation=orientation,progressive_jpeg=progressive,icc_profile_present=icc,
                             released_metadata_width=info.get('WIDTH'),released_metadata_height=info.get('HEIGHT'),
                             resized_width=rw,resized_height=rh,current_crop_top_left=current,historical_crop_top_left=historical,
                             offsets_differ=current!=historical,reference_id_hash_and_image_path_verified=True,
                             rgb_pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),resized_pixel_sha256=hashlib.sha256(resized.tobytes()).hexdigest()))
    table={}
    for previous_pass in [True,False]:
        group=[r for r in rows if r['previous_pass']==previous_pass]
        table['previous_pass' if previous_pass else 'previous_fail']=dict(images=len(group),offsets_differ=sum(r['offsets_differ'] for r in group),
                         nonidentity_exif=sum(r['exif_orientation'] not in (None,1) for r in group),modes=sorted({r['mode'] for r in group}),
                         formats=sorted({r['format'] for r in group}))
    result=dict(images=rows,summary=table,additional_64_accessed=False,test_images_accessed=False,forward_inference=False,
                candidate='Documented torchvision 0.8.2 half-up center-crop offsets, otherwise identical pinned extraction.',
                historical_image_change_limit='Current image and feature hashes/IDs verified; no independent historical pre-archive image snapshot is available.')
    (ROOT/'results/geometry_diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='images'}),flush=True)


if __name__=='__main__':main()
