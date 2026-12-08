<!--config
{"name": "music_clip", "version": 4,
 "grid": {"mode": "music", "min_part": 5.0, "split_over": 11.0, "split_bars": [5, 4]},
 "shots_from": "length",
 "shots_by_length": [[0, 4.5, 1, 2], [4.5, 7.5, 2, 2], [7.5, 10.5, 2, 3], [10.5, 99, 3, 4]],
 "words": {"min": 90, "max": 190},
 "reference_mode": "leads_lineup",
 "lipsync_default": "speakers",
 "limits": {"crowd_parts_max": 8, "sky_shots_max": 6, "silhouettes_max": 5, "place_repeat_max": 3,
            "back_and_forth": [6, 8]}}
-->

## What this format is
A music clip: scenes that hold long enough to read, cut on the lyric lines, with lots of characters.
- The brief decides the kind of clip: performance (the singer sings the lines), story (the characters live the
  song's story), concept or abstract (images, symbols, light, color, textures, nature, objects, dancers, no plot), or
  a mix. A brief that says nothing about it gets a mix of story and performance.
- In a story, concept or abstract clip nobody sings to the camera and every mouth stays closed, unless the brief asks
  for singing.
- A concept or abstract part may hold no person at all: one strong image that follows the meaning or the mood of its
  line, moving with the beat (a slow push, a drift, a morph, the light changing).

## Story and structure
- The story order follows the song. Each section of the structure gets its story beat.
- Settings follow each line (home, couch, kitchen, bedroom, party, the parents' living room, gym, rooftop and so on),
  not always outdoor crowds. Outdoor crowds only at a few peaks (at most `crowd_parts_max` parts).
- Instrumental parts (an intro, a solo) are the action peak of the story.
- The first part leaves the upper middle of the frame clean (a wide sky). The last part ends on a wide closing image.

## Shots
- Use the `shots` field of each part: about one shot every 2.5 to 4 seconds, never a cut every second.
- One part is one scene: its shots stay in the same place and continue the same action, so a cut moves the camera
  (wide, closer, reverse, the other singer) and never jumps to an unrelated moment. A new place or a flashback
  starts a new part, unless the line itself is the jump (a memory, a dream) and the shot says so.
- Each shot holds one clear action or one sung line that the viewer can follow to its end.
- Each shot as close as possible to its own sung line, in the order of the lines (the timing table says which line
  falls in which shot).
- `choir` lines (or wordless choir) are a group shot moving together in one shared pose (arms up, swaying, fists up),
  mouths closed. `lead` lines are one character alone acting the line.
- Back-and-forth (one lead alone, the other answers, the first again) in 6 to 8 parts across the clip, spread out, only
  where two or more lead lines follow each other.
- `line_plan` names the line topic each shot shows, for example "lead: Kai alone ..." or "choir: group ...".
- Solo moments and opening tropes: looking up at the sky with clouds rushing past, wind in the hair in slow motion, a
  hill or rooftop edge at the horizon, a silhouette against a huge sunset or the moon, running toward the camera then a
  freeze-frame jump, a hand reaching to the sky, petals across the screen, an eye close-up with a sparkle, a reflection
  in a window or a puddle, a back view walking into the light, the camera spinning around a hero pose. Looking at the
  sky at most `sky_shots_max` times, silhouettes at most `silhouettes_max` times in the whole clip.

## Cast, voices and lip sync
- The recurring leads have one stamped reference picture; everyone else comes from text.
- No lip sync unless the data gives the part a lip-sync character. Then every lip-sync shot (`lipsync.shots`, the
  shots that hold the singer's lines) is "<name> sings with clear lip movements, medium close-up, steady camera"
  (to the camera, or to the other singer in a duet); every other
  shot says "mouth closed".
- Every part shows at least one lead in at least one shot, unless the kind of clip the brief asks for leaves the
  leads out of that part (an abstract or concept image, a landscape, an object).

## Checklist
- Shots ordered by the sung lines; choir lines are group shots; lead lines show one character alone.
- 90 to 190 words.
- The crowd, sky, silhouette, place repeat and back-and-forth limits hold across the clip.
