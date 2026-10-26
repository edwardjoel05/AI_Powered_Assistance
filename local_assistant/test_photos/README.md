# Test photos

15 photos of places a blind user might be (hallways, station platforms, stairs, streets,
signs, a receipt), with 18 questions and what a correct answer should say in
`questions.csv`. Five are from ICDAR 2015, which was shot with a head-worn camera, so they
look like what the vest sees.

Get the photos (they aren't in git): `python scripts/get_test_photos.py`

Ask every question and see each answer next to the correct one:

    python -m apa_local replay --log test_photos/questions.csv --frames test_photos --label qwen3.5-2b-web

Text questions ("read the sign", "what's the total") get a sharper photo (960 px by default,
`camera.read_width`); add `--read-width 0` to send every photo at 640 px.

Results go to `data/replay.csv`: `answer_before` holds the correct answer, `answer_now` the
model's.

Sources (example images shipped with these open-source projects): ICDAR 2015 via
open-mmlab/mmocr, open-mmlab/mmsegmentation (NYU Depth classroom), QwenLM/Qwen2.5-VL
cookbooks, DepthAnything/Depth-Anything-V2. For testing only; not redistributed.
