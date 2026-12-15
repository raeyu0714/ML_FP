"""Official GlueFactory point GT on the shared Tiny-augmented camera data.

Only the camera/coordinate adapter is ours. The GT, depth sampling, projection
and epipolar function bodies are vendored unchanged from GlueFactory 2d17e3b3.
"""
import copy

import torch

from gf_geometry_gt import gt_matches_from_pose_depth
from gf_geometry_wrappers import Camera, Pose
from shared_window_method_lg import LGMethodCellRuntime
from shared_window_plan import canonical_sha

GT_POLICY = dict(source='cvg/glue-factory',
    commit='2d17e3b3bd7d30f0c828d4c4d3eac4ecefbf283d',
    function='gt_matches_from_pose_depth', positive_radius_px=3.,
    negative_radius_px=5., epi_th=5., cc_th=None,
    coordinates='XFeat zero-based centres +0.5 to COLMAP corner convention',
    official_gluefactory_gt=True,
    configuration_basis='published superpoint+lightglue_megadepth.yaml; historical LighterGlue yaml unavailable')


def gf_lg_recipe(arm, state):
    from lg_training_method import method_lg_recipe
    result = method_lg_recipe(arm, state)
    result.update(schema='shared-lg-gluefactory-gt-cell-v3',
                  geometry=copy.deepcopy(GT_POLICY),
                  readiness='native16 shared training with official public GT',
                  official_lg_training_reproduction=False)
    return result


@torch.no_grad()
def gf_lg_support(reference, batch):
    h, w = batch['im_A'].shape[-2:]
    detected = reference.detectAndCompute(torch.cat((batch['im_A'], batch['im_B'])),
                                          top_k=4096, detection_threshold=.05)
    features = [dict(xy=d['keypoints'].detach().clone(),
                     desc=d['descriptors'].detach().clone()) for d in detected]
    if len(features) != 16:
        raise ValueError('Expected8 image pairs from fixed original detector')
    result = []
    for i in range(8):
        a, b = features[i], features[i+8]
        if not len(a['xy']) or not len(b['xy']):
            raise ValueError('Empty original detector support; retain error, do not resample')
        cameras = []
        for key in ('K1', 'K2'):
            K = batch[key][i:i+1].float()
            cameras.append(Camera(torch.stack((K.new_full((1,), w), K.new_full((1,), h),
                K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]), -1)))
        data = dict(view0=dict(camera=cameras[0], depth=batch['im_A_depth'][i:i+1].float()),
                    view1=dict(camera=cameras[1], depth=batch['im_B_depth'][i:i+1].float()),
                    T_0to1=Pose.from_4x4mat(batch['T_1to2'][i:i+1].float()))
        gt = gt_matches_from_pose_depth((a['xy']+.5)[None], (b['xy']+.5)[None],
            data, pos_th=3., neg_th=5., epi_th=5., cc_th=None)
        labels = [gt['matches0'][0], gt['matches1'][0]]
        counts = dict(matched=[int((y>=0).sum()) for y in labels],
                      unmatched=[int((y==-1).sum()) for y in labels],
                      ignored=[int((y==-2).sum()) for y in labels])
        result.append(dict(features=[a, b], labels=labels, counts=counts, hw=(h, w)))
        del gt
    return result


def build_gf_lg_runtime(reference, arm, state):
    from shared_window_method_lg import build_method_lg_runtime
    runtime = build_method_lg_runtime(reference, arm, state)
    recipe = gf_lg_recipe(arm, state)
    for key in ('torch_version', 'runtime_rng_backend'):
        recipe[key] = runtime.recipe[key]
    recipe['support_policy'] = 'gluefactory-pose-depth-v1'
    runtime.recipe = recipe
    runtime.recipe_sha = canonical_sha(recipe)
    return runtime


def gf_actor_class():
    import ray
    from shared_window_gpu_worker import MethodCudaGroupWorker

    class GlueFactoryGroup(MethodCudaGroupWorker):
        lg_training_method = 'layer-confidence-official-gluefactory-gt-v3'

        def lg_source_modules(self):
            return super().lg_source_modules() + ('shared_window_gluefactory_gt.py',
                'gf_geometry_gt.py', 'gf_geometry_depth.py', 'gf_geometry_wrappers.py',
                'gf_geometry_epipolar.py', 'gf_geometry_utils.py', 'gf_geometry_homography.py')

        def lg_bindings(self):
            return build_gf_lg_runtime, gf_lg_support

        def import_progress(self, rows, source, old_root):
            # Same retained-state operation as shared_train; no scalar-only resume.
            from shared_window_checkpoints import TorchCheckpointStore
            old_store = TorchCheckpointStore(old_root, source_commit=source,
                recipe_sha256=self.config['recipe_sha256'], max_total_bytes=768*2**20,
                max_checkpoint_bytes=64*2**20,
                min_free_bytes=self.config['min_shared_free_bytes'])
            refs = {}
            for cell, row in rows.items():
                with self.timings.measure('import_checkpoint/'+cell):
                    state = old_store.load(row['checkpoint'], owner=cell,
                                           kind='cell', progress=row['updates'])
                    self.runtimes[cell].load_state_dict(state)
                    refs[cell] = self.store.save(state, owner=cell, kind='cell',
                        progress=row['updates'], generation='long-resume')
                    del state
                self.guard()
            return refs

    return ray.remote(num_gpus=1, num_cpus=2, max_restarts=0)(GlueFactoryGroup)
