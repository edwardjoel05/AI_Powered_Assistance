# Jetson Manual Startup Guide

This guide covers normal monitor-based operation of the AI Powered Assistance system on the Jetson.

## Normal startup

1. Connect the Waveshare CSI camera, USB speaker, monitor, keyboard, and power before turning on the Jetson.
2. Turn on the Jetson and wait approximately 45 seconds for Ubuntu and the detector to start.
3. The `apa-v03.service` startup service normally opens the detector full-screen automatically.
4. Confirm that the DisplayPort dashboard shows a changing FPS value, YOLO time, live camera image, microphone-input waveform, and speaker-output waveform.
5. Confirm that spoken warnings come from the USB speaker at 15 percent volume.
6. Tap the on-screen `TAP TO ASK` button, speak, and tap `TAP TO SEND` to send the current camera image and microphone audio to the cloud assistant.
7. From the directly connected development computer, the same view is available at `http://192.168.137.2:8080/`.

The browser address above is a live controller, not a sample image. Tap either its large `TAP TO ASK` control or the small matching control inside the streamed dashboard, speak, and tap again to submit.

The automatic startup is intentional and is not caused by an improper prior shutdown.

## Start or restart the normal system from a terminal

Open Terminal on the Jetson and run:

```bash
sudo systemctl restart apa-v03.service
```

The application takes approximately 30–45 seconds to reopen because the service waits for the desktop and camera to become ready.

Check whether it is running:

```bash
systemctl status apa-v03.service --no-pager
```

Watch the live performance log:

```bash
tail -f ~/apa-autostart.log
```

## Run it manually in the terminal

Stop the automatic service first so two applications do not compete for the CSI camera:

```bash
sudo systemctl stop apa-v03.service
cd ~/AI_Powered_Assistance/V0.3
APA_CONFIG=~/AI_Powered_Assistance/V0.3/config.yaml ./scripts/run_live.sh
```

Press `Ctrl+C` in the terminal to end that manual run.

Return to automatic operation:

```bash
sudo systemctl start apa-v03.service
```

## Enable or disable startup at boot

Enable automatic startup:

```bash
sudo systemctl enable apa-v03.service
```

Disable automatic startup while keeping manual operation available:

```bash
sudo systemctl disable apa-v03.service
```

## On-screen controls

| Control | Result |
|---|---|
| `SPACE` or `PAUSE` | Pause or resume processing |
| `L` or the power button | Switch between full and low-power processing |
| `TAP TO ASK`, then `TAP TO SEND` | Start and submit a cloud question |
| `T` | Start or stop a push-to-talk recording without a mouse |
| Hold physical button, then release | Show the pressed indicator, record the question, and submit it |
| `Q` or `DESKTOP` | Exit to the Ubuntu desktop |
| `S` twice or `SHUTDOWN` twice | Shut down the Jetson safely |

## Cloud key and Internet recovery

The local camera, detection, warning voice, and oscilloscopes work without Internet. Cloud push-to-talk additionally requires a Gemini key in the protected file `/etc/apa/cloud.env`:

```bash
sudo install -d -m 700 /etc/apa
sudo cp ~/AI_Powered_Assistance/V0.3/systemd/cloud.env.example /etc/apa/cloud.env
sudo chmod 600 /etc/apa/cloud.env
sudo nano /etc/apa/cloud.env
sudo systemctl restart apa-v03.service
```

The saved `VUPlay` Wi-Fi profile is the preferred Internet connection and reconnects automatically when visible. The `apa-network-watchdog.service` checks Internet availability and, after repeated failure, tries other visible saved Wi-Fi or phone-hotspot profiles. It does not alter the direct Ethernet connection. Check it with:

```bash
systemctl status apa-network-watchdog.service --no-pager
journalctl -u apa-network-watchdog.service -n 40 --no-pager
```

The direct Ethernet profile is intentionally not the default Internet route because `192.168.137.1` does not currently forward Internet traffic. SSH at `192.168.137.2` still works over Ethernet while VUGuest or a phone hotspot supplies Internet. VUGuest may periodically require its guest terms to be accepted again.

## Safe shutdown

Use the on-screen `SHUTDOWN` button twice, or run:

```bash
sudo shutdown -h now
```

Wait until the Jetson has fully shut down before disconnecting power or changing CSI camera connections.

## If the camera or display does not appear

1. Verify that only one detector process is running with `systemctl status apa-v03.service`.
2. Restart the application with `sudo systemctl restart apa-v03.service`.
3. Check the most recent messages with `tail -80 ~/apa-autostart.log`.
4. Verify that the CSI ribbon was connected while the Jetson was powered off.
5. Reboot with `sudo reboot` only after the above checks.
