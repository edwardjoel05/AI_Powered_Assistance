# test/

Held-out sets: run each version once, grade, and never change prompts, filters or code
because of their answers. Once a fix is picked because of a test set, move it to `dev/`
(with a note in its README), and write a new test set before any model sees its photos.
See [../README.md](../README.md).
