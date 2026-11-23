# Camera colour calibration (installed Nov 23 2026)

Without this file the IMX219 images come out pink, with pink corners and a green centre:
JetPack has no colour/lens-shading tuning for this module. `camera_overrides.isp` is
Waveshare's file (https://files.waveshare.com/upload/e/eb/Camera_overrides.tar.gz,
sha256 c6b8caff…38ec). Install on the board:

    sudo cp camera_overrides.isp /var/nvidia/nvcam/settings/
    sudo chmod 664 /var/nvidia/nvcam/settings/camera_overrides.isp
    sudo chown root:root /var/nvidia/nvcam/settings/camera_overrides.isp
    sudo systemctl restart nvargus-daemon

Undo: delete the file and restart nvargus-daemon. nvargus logs "Invalid isp config
attribute: em.*" for a few lines on R36; those lines are ignored and the fix still works.
The remote-control test showed the lens also passes infrared, so strong sunlight may
still shift colours a little.
