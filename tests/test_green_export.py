"""PNG display scaling must not change float predictions or metric units."""
import sys
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation.green_export import DEFAULT_EXPORT, export_pair


class ExportTests(unittest.TestCase):
    def test_independent_median_with_negative_prediction(self):
        pred=np.array([[-100,-80,-20]],dtype=np.float32)
        gt=np.array([[4,6,8]],dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            meta=export_pair(tmp,'d0',pred,gt,DEFAULT_EXPORT)['png']
            self.assertFalse(meta['shared_range'])
            self.assertEqual(meta['range_source'],'per_image_median')
            for key,limits,pixels in [('restored',[-140,-20],[85,128,255]),('gt',[4,8],[0,128,255])]:
                self.assertEqual(meta['files'][key]['range_dn'],limits)
                with Image.open(Path(tmp)/f'd0_{key}.png') as im:
                    np.testing.assert_array_equal(np.asarray(im),[pixels])

    def test_shared_target_range_and_exact_float_tiff(self):
        prediction=np.array([[-15.625,50],[200,400]],dtype=np.float32)
        target=np.array([[0,100],[200,300]],dtype=np.float32)
        settings=dict(DEFAULT_EXPORT,png_percentiles=[0,100],tiff=True,tiff_files="all")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            captures=(target+10, target+20, target+30)
            meta=export_pair(path,"d0",prediction,target,settings,captures=captures)
            json.dumps(meta)
            for label, expected in zip(('restored','gt','full','masked_blur','masked_blur_complement'),
                                       (prediction,target,*captures)):
                image=tifffile.imread(path/meta['float_tiff']['files'][label])
                self.assertEqual(image.dtype,np.float32)
                np.testing.assert_array_equal(image,expected)
            self.assertFalse(list(path.glob('*.DAT')))
            with Image.open(path/'d0_restored.png') as im:
                self.assertEqual(im.mode,'L')
                np.testing.assert_array_equal(np.asarray(im),np.rint(np.clip(prediction.astype(float)/300,0,1)*255).astype('uint8'))
            with Image.open(path/'d0_gt.png') as im:
                np.testing.assert_array_equal(np.asarray(im),np.array([[0,85],[170,255]],dtype='uint8'))
            self.assertEqual(meta['png']['range_dn'],[0,300])

    def test_fixed_range_and_constant_target(self):
        a=np.full((2,2),100,dtype='float32')
        with tempfile.TemporaryDirectory() as tmp:
            meta=export_pair(Path(tmp),'d0',a,a,DEFAULT_EXPORT)
            json.dumps(meta)
            with Image.open(Path(tmp)/'d0_restored.png') as im:
                self.assertEqual(im.getextrema(),(128,128))
            meta=export_pair(Path(tmp),'d2',a,a,dict(DEFAULT_EXPORT,png_percentiles=[0.5,99.5]))
            self.assertTrue(meta['png']['constant_target_fallback'])
            meta=export_pair(Path(tmp),'d1',a,a,dict(DEFAULT_EXPORT,png_range_dn=[0,200]))
            self.assertEqual(meta['png']['range_source'],'fixed')
            with Image.open(Path(tmp)/'d1_restored.png') as im:
                self.assertTrue((np.asarray(im)==128).all())

    def test_png_can_be_disabled(self):
        a=np.ones((2,2),dtype='float32')
        with tempfile.TemporaryDirectory() as tmp:
            export_pair(Path(tmp),'d0',a,a,dict(DEFAULT_EXPORT,png=False,tiff=True,tiff_files="all"))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),['d0_gt.tiff','d0_restored.tiff'])

    def test_final_tiff_selection(self):
        a=np.ones((2,2),dtype='float32')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            export_pair(path,'d5',a,a,DEFAULT_EXPORT)
            self.assertFalse(list(path.glob('*.tiff')))
            for name in ('d5','d6'):
                export_pair(path,name,a,a,dict(DEFAULT_EXPORT,tiff=True),captures=(a,a,a))
            self.assertEqual([p.name for p in path.glob('*.tiff')],['d5_restored.tiff'])

    def test_preview_tiff_is_independent_of_final_tiff(self):
        import torch
        from unittest.mock import patch
        from experiment.green import save_preview
        x=torch.tensor([[[[1.,2.,6.]]]])
        mask=torch.tensor([[[[1.,0.,1.]]]])
        cfg=dict(data=dict(train=['d0']),export=dict(DEFAULT_EXPORT,tiff=True,tiff_files="all"))
        model=torch.nn.Identity()
        model.input_mode='real'
        with tempfile.TemporaryDirectory() as tmp, patch('experiment.green.predict_sample',
                return_value=(x,x,None,mask,(x,x,x))):
            for i in (1,2):
                if i==2:
                    cfg['export']=dict(DEFAULT_EXPORT,preview_tiff=True,tiff=False)
                folder=Path(tmp)/save_preview(model,None,cfg,'cpu',Path(tmp),i)
                self.assertEqual(len(list(folder.glob('*.tiff'))),0 if i==1 else 5)
                self.assertEqual(len(list(folder.glob('*.png'))),7)
                with Image.open(folder/'d0_masked_blur.png') as im:
                    self.assertEqual(im.getpixel((1,0)),128)


if __name__=='__main__':
    unittest.main()
