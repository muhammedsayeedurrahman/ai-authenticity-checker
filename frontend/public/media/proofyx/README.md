# ProofyX media

| Folder | Contents | Source |
| --- | --- | --- |
| `abrar/` | Default landing and dashboard clips (`*_1920w.mp4`, `*_1280w.mp4`, `*_poster.jpg`) | Derived from the authorised `abrar.mp4` by `frontend/scripts/build_abrar_clips.sh` |
| `rendered/` | First-party Three.js renders | `frontend/scripts/render_media.mjs` (dev route `/__capture`) |
| `optical/`, `posters/` | Original uploaded films | Kept byte-for-byte unmodified; selected with `VITE_MEDIA_SOURCE=original` |

The active set is chosen in `src/data/mediaLibrary.js`. Clips are played by `CinematicInstrumentVideo`.
