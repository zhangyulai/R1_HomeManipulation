"""Use the desktop viewer's existing OpenGL context for synchronous V6 exposures."""

import mujoco as mj
import numpy as np
from vision.camera import Cameras


class SensorBuffer:
    """Same two RGB/depth passes as MuJoCo's renderer, using a borrowed framebuffer."""

    def __init__(self, model, context, width, height):
        if context.offWidth < width or context.offHeight < height:
            raise ValueError("Camera resolution exceeds the offscreen framebuffer")
        self.m, self.gl = model, context
        self.shape = (height, width)
        self.rect = mj.MjrRect(0, 0, width, height)
        self.scene = mj.MjvScene(model, maxgeom=max(2600, model.ngeom + 200))
        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        self.depth = False

    def update_scene(self, data, camera, scene_option):
        self.cam.fixedcamid = self.m.camera(camera).id
        mj.mjv_updateScene(self.m, data, scene_option, None, self.cam,
                           mj.mjtCatBit.mjCAT_ALL, self.scene)

    def enable_depth_rendering(self):
        self.depth = True

    def disable_depth_rendering(self):
        self.depth = False

    def render(self):
        scene = self.scene
        if not self.depth:
            rgb = np.empty((*self.shape, 3), dtype=np.uint8)
            mj.mjr_render(self.rect, scene, self.gl)
            mj.mjr_readPixels(rgb, None, self.rect, self.gl)
            return rgb[::-1].copy()

        flags = scene.flags.copy()
        try:
            scene.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
            scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
            z = np.empty(self.shape, dtype=np.float32)
            mj.mjr_render(self.rect, scene, self.gl)
            mj.mjr_readPixels(None, z, self.rect, self.gl)
        finally:
            scene.flags[:] = flags

        # Match the projection precision and reversed Z convention of mj.Renderer.
        near = np.float32(self.m.stat.extent * self.m.vis.map.znear)
        far = np.float32(self.m.stat.extent * self.m.vis.map.zfar)
        z = z[::-1].astype(np.float64)
        if scene.camera[0].orthographic:
            return (far - z * (far - near)).astype(np.float32)
        half = np.float32(0.5)
        offset = half * ((far + near) / (far - near)) - half
        scale = half * ((np.float32(2) * far * near) / (far - near))
        return (scale / (z + offset)).astype(np.float32)


class WindowCameras(Cameras):
    """Keep V6 calibration, camera selection and synchronization on the window thread."""

    def __init__(self, camera, context):
        self.m, self.opt = camera.m, camera.opt
        self.width, self.height = camera.width, camera.height
        self.renderer = SensorBuffer(self.m, context, self.width, self.height)

    def capture(self, data, name):
        if self.renderer is None:
            raise RuntimeError("Camera is closed")
        gl = self.renderer.gl
        old_depth = gl.readDepthMap
        old_buffer = gl.currentBuffer
        try:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, gl)
            gl.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZEROFAR
            return self._capture(data, name)
        finally:
            gl.readDepthMap = old_depth
            mj.mjr_setBuffer(old_buffer, gl)

    def close(self):
        # The viewer alone owns and frees the MjrContext.
        self.renderer = None
