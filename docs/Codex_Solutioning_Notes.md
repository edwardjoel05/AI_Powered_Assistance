# Codex Solutioning Notes
2026-09-22: The Jetson repeatedly reset or dropped its direct-link SSH connection during environment and PyTorch checks.
2026-09-22: The Jetson cooling assembly/fan area was reported as very hot while the connection failures occurred.
2026-09-22: ICMP checks showed intermittent loss followed by complete loss of reachability, including SSH port 22 becoming unavailable.
2026-09-22: After a manual restart, the Jetson booted at 19:26:12 and briefly restored SSH before another connection reset.
2026-09-22: Previous-boot diagnostics were unavailable because persistent systemd journal storage was not enabled.
2026-09-22: Thermal shutdown, cooling failure, or unstable power remain leading hypotheses and require hardware inspection before more GPU/API testing.
2026-09-27: The Jetson became reachable at 12:40:19 EDT and dropped offline again at 12:43:17 EDT during camera inventory.
2026-09-27: Immediately before the second outage, the live IMX219 pipeline reported CPU/GPU temperatures of 56-59 C, input power near 12 W, and pack voltage near 12.53 V.
2026-09-27: The Jetson exposes the existing IMX219 as /dev/video0 and a new device named 3D USB Camera as /dev/video1 and /dev/video2.
2026-09-27: The existing IMX219 plus YOLO-World plus software depth pipeline ran at approximately 8.6-8.9 FPS, with detector latency near 34 ms and depth latency near 45 ms.
2026-09-27: The new camera identifies as USB 32e4:9750 and emits synchronized side-by-side MJPEG on /dev/video1; /dev/video2 exposes no capture formats.
2026-09-27: Supported stereo modes reported by V4L2 are 2560x960, 2560x720, 1280x480, and 640x240 at 30 or 60 FPS.
2026-09-27: A live 2560x720 at 60 FPS capture test delivered 45.49 FPS while the existing CSI detection app was also running.
2026-09-27: Sample left and right 1280x720 views were captured successfully; the camera was aimed mostly at the ceiling during this test and needs a forward-facing mount for useful model comparison.
2026-09-27: The apparent Jetson power-offs were direct Ethernet outages: the boot ID remained a0005daa-ec26-4c7d-bc1c-03f24dd03177 and uptime continued across multiple losses of SSH and ping.
2026-09-27: NetworkManager remained in the getting-IP-configuration state because the direct Windows-to-Jetson cable had no DHCP server; only an IPv6 link-local address was present.
2026-09-27: The Jetson Ethernet device uses the r8168 8.053.00-NAPI driver, remained kernel-link-up, and reported no NETDEV watchdog or link-down event during the observed outages.
2026-09-27: Disabling Cloudflare WARP did not by itself restore reachability; Radmin VPN remained enabled, but interface-scoped direct-link tests excluded its routes from the immediate failure path.
2026-09-27: Wired connection 1 was changed to persistent static IPv4 192.168.137.2/24 with no default route, and the Windows host at 192.168.137.1 then completed 10 of 10 pings below 1 ms.
2026-09-27: Windows Internet Connection Sharing was visibly enabled from Wi-Fi 2 to Ethernet, but the Jetson could reach only 192.168.137.1; raw outbound HTTPS through the PC still timed out, so Windows NAT remains unresolved.
2026-09-27: The new stereo camera delivered 55.76 FPS for the left eye and 54.07 FPS for the right eye at 1280x720 output while capturing 2560x720 MJPEG at a requested 60 FPS.
2026-09-27: The YOLO11n TensorRT fast path completed a 300-frame headless test at approximately 28 FPS after warmup, with detector times commonly 12-24 ms, no depth model, 11-12 W draw, and temperatures near 55-58 C.
2026-09-27: The persistent graphical service now launches config.fast-path.yaml on the USB stereo left eye and runs at approximately 15 FPS with detector latency near 30 ms, about twice the previous full-pipeline frame rate.
2026-09-27: The Jetson wireless antennas were reported as removed; the Wi-Fi radio still discovered campus networks at approximately 24-45 percent signal, making disconnected antennas a leading cause of weak direct Wi-Fi but not of the separate wired Ethernet/Windows ICS failure.
2026-09-27: The stereo USB left-eye profile became the V0.2 default for both direct CLI launches and the production startup service; the prior config.yaml CSI profile remains available as a legacy fallback.
2026-09-27: A fresh 240-frame default-camera test ran near 20 FPS with 27-28 ms warm detector latency and produced an annotated capture, but YOLO11n falsely labeled a close partial view of a person's hair as cat at 54 percent confidence, confirming that forward mounting and representative validation scenes are required before threshold tuning.
2026-09-27: A replacement CSI camera was connected while the Jetson was powered; before reboot it exposed a stale IMX219 video node but failed both Argus and raw V4L2 streaming, and after reboot no CSI device was detected.
2026-09-27: After the CSI device disappeared, the stereo USB camera moved from /dev/video1 to /dev/video0, so the default profile was changed to its stable /dev/v4l/by-id index0 path.
2026-09-27: Enabling the Jetson Camera IMX219 Dual hardware profile restored both CSI cameras after reboot; CAM0 maps to imx219 9-0010 and CAM1 maps to imx219 10-0010.
2026-09-27: CAM0 and CAM1 expose identical IMX219 modes up to 3280x2464 at 20 FPS and 1280x720 at 59 FPS, so their practical difference is lens, image quality, orientation, and mounting rather than capture-mode capability.
2026-09-27: Fresh 1280x720 frames from CAM0, CAM1, and the stereo USB left eye were evaluated with the same YOLO11n TensorRT engine; CAM0 falsely labeled a chair-like region as toilet at 37 percent, CAM1 falsely labeled an access point as chair at 43 percent, and the USB frame produced no detection.
2026-09-27: The fresh comparison frames were aimed at the ceiling or sideways, so they are valid for connectivity, field-of-view, and gross image-quality checks but not for final obstacle-detection accuracy ranking.
2026-09-27: The fresh CSI frames measured approximately 158-164 Laplacian variance while the wider USB frame measured 23 under a different scene; the non-standardized framing prevents treating this sharpness result as a controlled sensor benchmark.
2026-09-27: The stereo USB camera delivered approximately 50 FPS per eye at 1280x720 on the current boot and remained the strongest primary-camera candidate because it combines wide coverage, high capture rate, and future calibrated metric depth.
2026-09-27: The connected USB speaker was detected as a PulseAudio sink and completed two pyttsx3 speech tests, but the default sink reverted to Jetson analog audio after reboot.
2026-09-27: The production launcher now selects the first attached USB audio sink at 85 percent volume on every start so local spoken warnings do not silently return to the analog output after reboot.
2026-09-27: Current Ultralytics documentation identifies YOLO26 as the newest family and TensorRT as the preferred Jetson deployment format, but YOLO26n should remain an A/B candidate until it is exported on this exact Orin and beats the already working YOLO11n engine on project-specific recall and end-to-end latency.
2026-09-27: Cropping the forward-path region improves relevance and effective object scale but does not reduce fixed-shape TensorRT inference cost by itself; meaningful speed gains require a smaller exported input shape, reduced precision, frame skipping, or a more efficient engine.
2026-09-28: The camera and speaker evidence was consolidated into docs/Camera_and_Speaker_Evaluation_Report.md; the selected architecture is the USB stereo camera as the sole primary forward camera, YOLO11n TensorRT on one eye, future calibrated stereo depth, and the CSI cameras retained only for secondary or fallback use.
2026-09-28: The remaining performance unknowns are controlled per-camera obstacle recall, calibrated stereo distance error, and complete detection-to-audible-warning latency.
2026-09-28: Camera inventory clarification from the user: the project owns a Waveshare CSI-class mono camera with approximately 150-degree FOV from an Ethink listing at $31.90 on the 9/13 personal order, two Arducam IMX219 CSI modules from the spring BOM at $15.99 each, and an ELP dual-lens USB module from the 9/13 cart at $66.15.
2026-09-28: Prior role labels describing the Waveshare as the current worn or midterm camera, the Arducams as bench-only, and the ELP as spare were explicitly identified as an old theory and shall not override the current evidence-based camera recommendation.
2026-09-28: The ELP dual-lens USB stereo camera remains the leading primary-camera recommendation while accuracy-first one-eye, two-eye, stereo-depth, and LiDAR-assisted configurations remain open for controlled comparison.
2026-09-29: Stakeholder feedback challenged the ELP recommendation because two image sensors add hardware cost and review risk; the ELP shall be dropped promptly in favor of the Waveshare unless measured stereo benefits justify that cost.
2026-09-29: Higher field of view is considered straightforward to justify, strengthening the case for the approximately 150-degree-FOV Waveshare camera.
2026-09-29: Hard data comparing monocular and binocular distance estimation is requested for the Thursday, 2026-10-01 meeting.
2026-09-29: The planned Thursday, 2026-10-01 working session is to mount the Waveshare camera if it is not already mounted, load the code onto the unit, and record the required videos.
2026-09-29: The desired Thursday outcome is a system ready for the Tuesday, 2026-10-06 review except for small tweaks.
2026-09-29: An shall bring the project hardware to the Thursday, 2026-10-01 meeting.
2026-09-29: The Thursday, 2026-10-01 meeting should be scheduled longer than a normal meeting.
2026-09-29: The exact definition of hard data, acceptable stereo advantage, video test scenes, and extended meeting duration remain to be determined.
2026-09-29: Live outdoor capture identified CSI sensor 0 as the Waveshare mono camera and the stable USB by-id index0 device as the ELP side-by-side stereo camera.
2026-09-29: The Waveshare captured 180 frames at 60.06 FPS; the ELP captured 180 left-eye frames at 56.46 FPS and 180 right-eye frames at 56.65 FPS.
2026-09-29: With the same YOLO11n TensorRT detector and central 70-percent ROI, the Waveshare application ran near 30 FPS with approximately 29-millisecond detector latency while ELP-left ran near 17-18 FPS with approximately 29-32-millisecond detector latency.
2026-09-29: Outdoor annotated frames confirmed person detection on both the Waveshare and ELP, but moving subjects and different final-frame composition prevent treating cue counts or confidence as a controlled accuracy comparison.
2026-09-29: The Waveshare mono camera is selected as the current production camera based on simpler hardware and higher measured application throughput; the ELP is retained for calibrated stereo-depth evaluation.
2026-09-29: The Jetson currently caches only Depth Anything V2 Metric Indoor Small, so outdoor use can measure efficiency but not defensible metric accuracy without an outdoor model or separate calibration.
2026-09-29: OpenCV 4.8.0 on the Jetson provides StereoSGBM support for the planned ELP depth evaluation.
2026-09-29: Waveshare plus YOLO11n TensorRT plus the cached indoor monocular depth model ran near 10-11.5 FPS after warm-up, with detector latency near 16-19 ms, depth latency near 57 ms, and total power near 11.3-11.6 W.
2026-09-29: The Waveshare no-depth safety path remains the production default because it ran near 30 FPS; monocular and stereo depth remain evaluation profiles until accuracy and efficiency are validated.
2026-09-29: Stereo calibration and depth-evaluation tools were added to collect checkerboard pairs, save metric calibration, compute StereoSGBM depth, and report processing FPS, valid-depth rate, and error against a measured target.
2026-09-29: Final camera direction is Waveshare mono for production with LiDAR planned for safety-critical metric distance; visual monocular depth may remain a secondary or fallback signal.
2026-09-29: ELP stereo remains evaluation-only and must be overwhelmingly better rather than merely comparable to replace the Waveshare.
2026-09-29: The proposed stereo re-entry gate is at least 50-percent lower distance error and invalid-estimate rate, at least 20 end-to-end FPS, and sufficient dense-depth value to eliminate the need for LiDAR.
2026-09-29: V0.3 was defined as a Waveshare-only production runtime; ELP and USB live-camera paths are rejected while recorded media and synthetic sources remain available for testing.
2026-09-29: V0.3 uses the proven YOLO11n TensorRT path, central forward ROI, offline cues, and no learned depth in the default production configuration.
2026-09-29: The visual demonstration was explicitly deferred to a later work session.
2026-09-29: The V0.3 test suite passed on the Jetson with 45 tests passing and 2 model-weight-dependent tests skipped.
2026-09-29: A 120-frame V0.3 Waveshare-only live smoke test completed at approximately 30 FPS after TensorRT warm-up, saved an annotated frame, and confirmed that depth was disabled in the production profile.
2026-09-29: The existing V0.2 production service was restored and reported active after the isolated V0.3 hardware test.
