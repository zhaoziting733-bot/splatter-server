"""Use the script's deterministic scene to exercise the real export+previews."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import cv2
import numpy as np
import shutil, sys
from plyfile import PlyData, PlyElement
import splatter_pipeline as pipeline

root=Path(__file__).resolve().parent
with TemporaryDirectory() as tmp:
    job=Path(tmp)
    (job/"datasets/fixture/Frames").mkdir(parents=True)
    (job/"refined/global/refined_sfm_combined").mkdir(parents=True)
    (job/"datasets/fixture/Frames/example.jpeg").touch()
    def seed(args):
        model=PlyData.read(str(root/"diorama.ply"))["vertex"].data
        # Reverse the post-filter transform to keep the test room upright.
        model=pipeline.transform_splat_data(model,scale=1.,R=pipeline.PRE_ROTATION_MATRIX.T,t=np.zeros(3))
        PlyData([PlyElement.describe(model,"vertex")],text=False).write(str(args.output_ply))
    with patch.object(pipeline.preprocessing,"preprocess"), patch("pycolmap.undistort_images"), \
         patch.object(pipeline.local_main,"train_splat"), patch.object(pipeline.filter_splats,"main",seed):
        result=pipeline.run_colmap_single_splat(job,30)
    names=[Path(x).name for x in result["outputs"]]
    assert names==["splat_rot.splat","preview_top.jpg","preview_angle.jpg","preview.mp4"], names
    paths=[Path(x) for x in result["outputs"]]
    assert paths[0].stat().st_size==32217*32
    for p in paths:
        assert p.is_file() and p.stat().st_size
        print(p.name,p.stat().st_size)
    for p in paths[1:3]:
        data=cv2.imread(str(p))
        assert data.shape==(1024,1024,3) and data.std()>12
    video=paths[-1]
    capture=cv2.VideoCapture(str(video))
    assert capture.isOpened() and capture.get(cv2.CAP_PROP_FPS)==30
    raw=video.read_bytes()
    assert raw.index(b"moov")<raw.index(b"mdat") and b"avc1" in raw
    count=0
    deltas=[]
    while True:
        good,frame=capture.read()
        if not good: break
        assert frame.shape==(720,1280,3) and frame.std()>10
        if count==0:first=frame
        else:deltas.append(np.mean(cv2.absdiff(last,frame)))
        last=frame
        count+=1
    capture.release()
    assert count==180 and min(deltas)>0
    wrap=np.mean(cv2.absdiff(first,last))
    print("Decoded",count,"frames. Mean absolute differences between neighboring frames",
          np.round(np.percentile(deltas,[0,50,100]),2),"wrap",round(wrap,2))
    assert wrap < max(deltas)*1.5
    for p in paths[1:]:shutil.copy2(p, root/p.name)
    print("PASS synthetic fixture, real postprocessing, conversion and preview encoding")
