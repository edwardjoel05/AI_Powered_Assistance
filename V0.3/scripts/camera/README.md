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
The module is a Waveshare IMX219-160 IR-CUT (Amazon B08RBVTLGH, 162° FOV). Its IR-cut
filter is controlled by the unlabeled "IO" pad (small plated hole beside the lens holder,
between the two big 3.3 V screw rings). Tested Nov 23: left unconnected it sits low, so
the filter is in DAY mode (IR blocked), which is what we want. Pulling it to 3.3 V through
330 ohm clicks the filter into night mode and the image turns purple. Don't connect it.
