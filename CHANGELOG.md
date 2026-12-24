# Changelog

## 4.1.0

The Christmas edition.

* Fixed for new installations: the nodes find the voice where `get_models.py` puts it, also
  when `HF_HOME` is not set. With 4.0.0 you could download the voice and still be told that
  it was missing. Nothing has to be downloaded again.
* Fixed for the portable ComfyUI for Windows: its Python did not find the drawing helpers, so
  every drawn picture came from a single process: on one PC a report took 440 seconds and now takes 195.
* A missing voice is said as soon as you press Run, no longer after the pictures are made, and
  the command in the log can be pasted into PowerShell. `get_models.py` only says "Ready" when
  this Python can really speak with the voice.
* Works on more computers: a ComfyUI folder that cannot be written to, no `ffprobe`, and an
  installed `ffmpeg` that does not run or has no H.264, as on Fedora. Without an NVIDIA card,
  Qwen is only used when the computer, or the container, has enough free memory. A drawing
  helper that hangs is stopped after five minutes, and the report goes on without it.
* User names with a space in them stay out of messages and logs, too, also on network drives.
* AI pictures, off unless you switch them on in DMM Scene Source (`ai_pictures`): a shot
  with no real picture is painted by Z-Image Turbo and moved by LTX, instead of drawn. The
  local Qwen writes both prompts for every shot from the data of the place, and its words
  are checked against that data. Real camera and satellite films stay as they are, every
  such picture is labelled as made by AI, and its prompts are kept in the report's
  manifest. In Santa mode at least one shot shows the traveller up close.
* Santa mode, off unless you switch it on in DMM Scene Source: the gift-bringer of the
  country travels through the real pictures and the real streets of the place, drawn in and
  labelled. La Befana, Sinterklaas, the Three Kings, Ded Moroz, the Yule Lads and others,
  each on their own nights and in their own regions; `around 1900` uses older customs where
  DMM has them. No AI. A gold trail on the opening globe leads from the traveller's home to
  the place. The report ends with a flight past the mapped buildings and saves a postcard
  next to it. Roof shapes come from a new source, the Overpass API; it is only asked in this
  mode, and the roofs stay flat when it does not answer. The last parcel holds a scarf, a
  wreath or a string of bells, depending on the place. Graphs saved before this still load.
* A new workflow, `DMM_santa_report`, opens in Santa mode, laid out as a Christmas tree. All
  four workflows have a picture in ComfyUI's template browser.
* `scripts/dmm_santa_route.py` makes one Santa report for each of 54 stops around the world,
  or for your own list, in the order midnight reaches them: a folder for a media player.
* Snow lies on the drawn towns where the weather data says it does, and the voice gives its
  depth.
* Every report is equally loud, at -14 LUFS, the level of YouTube. One sharp "p" used to
  set the volume of a whole report: 52 of them were up to 5.6 dB apart, and all too quiet.
* Every report has its captions next to it (`.srt`), timed to the voice. Its `.json` file
  lists the credits it owes.
* The voice says about 80 names properly that it used to get wrong: the gift-bringers and
  places such as Kyoto, Tbilisi, Oaxaca and Brno. Letters as in Huế are no longer spelled
  out ("H, U, letter one E B F").
* Beneath your feet: a report now ends on the ground under the place, cut open.
  The cut comes in from the edge of an 80 km block and turns below the place, so
  hills and the drop to the sea floor show at a glance. Lakes are filled up to their
  shore: of Lake Superior and Lake Baikal the height data has the bed. One spoken sentence
  gives the heights and makes a report a few seconds longer. The slice takes over part
  of the closing flyover. There is none beyond 84 degrees or within 40 km of the
  180 degree line, where the height data does not meet; reports there end as before.
* Installing the pack no longer updates the `transformers` library that other packs share.
  Only the optional Qwen needs a new one, and `get_models.py --qwen` says so when it does.
* First full reports on Linux and on a Mac (Apple Silicon), each in a clean ComfyUI.
* In the United States a report speaks and draws in miles and feet, and names the state
  instead of the country. British reports give distances in miles.
* The voice says "with light snow" and "with fog", no longer "19 degrees and light snow", and
  "an extreme cold warning" and "an orange alert", no longer "a extreme" and "a orange". Nor
  does it say "in 1 minutes" or "waves are 0.0 metres" any more. A new test reads what the
  voice would say about a place in every country.
* About 120 odd names in the list of places read as a person would say them: "Paris" for
  "Paris 15 Vaugirard", "San Sebastián" for "Donostia / San Sebastián".
* The voice says where an earthquake was in words: "north-northeast of", not "NNE of".
* Two reports at once, in one workflow or in two programs, no longer share clip files, which
  could put the pictures of one place into the report about another.
* A download that breaks off halfway no longer stops a report.
* The sights that people know come first: the map tells in how many languages each has a
  name. The flyover of Paris names Notre-Dame, and Santa flies past the Woolworth Building
  in New York. Underground stations are left out.
* The globe of the opening turns on its axis. On the way to Sydney or Auckland it tipped
  over the South Pole.
* The opening shows the height of the ground, no longer that of the rooftops: New York was
  at 44 m and New Orleans at 20 m. It says when a place lies below sea level; Death Valley
  stood at 0 m.
* At the end only the music fades out, no longer the voice's last words with it.
* When an airport report stands in for the weather service, its codes ("-SHRA") are put
  into words ("light showers"), so the rain is spoken and drawn.
* Snow showers are drawn as snow; before, rain fell between the flakes.
* Daily satellite pictures that reach the polar night say why a part is black.
* The map of a dense city is read two to three times faster, in every drawing helper.
* Bad points in the open height data are found by comparing two zoom levels:
  Bermuda, 79 m at its highest, had a needle of 482 m. Masts and pylons on flat land,
  which both levels know, are taken off too.
* Satellite pictures near the 180 degree line are whole again. NASA leaves what
  lies past the line black: about a third of the opening shot in Suva, 5 to 8% in
  Auckland and Wellington, and half of the closing view at sea near Fiji. Both
  sides are now fetched and joined.
* Films with one satellite picture a day show the date of the place. Around New
  Zealand and Fiji it was a day ahead.
* Coordinates far from any town are told apart into land and water with the bundled
  outlines of the Earth. The Sahara and Antarctica were called "the open ocean", and a
  place at sea could get a drawn city skyline.
* Reading a map tile while another thread saves it no longer ends a run on Windows, and
  the lock on the graphics card is given back even when another program is reading it.
* Corrected the README: Open-Meteo's free service is for non-commercial use, as
  the flight feeds are. It had listed only the flight feeds.

## 4.0.0

A rebuild of Data Media Machine. Any place on Earth, not only Los Angeles.

* Place lookup from a bundled GeoNames table, with Open-Meteo geocoding as a
  fallback; `lat, lon` works everywhere, including at sea.
* DMM Locate can pick a random place: any point on Earth, then the closest
  town. The same seed gives the same town.
* Eleven free data providers in eight lanes, fetched in parallel under a hard
  deadline; a failed lane is left out, never invented.
* Live cameras from Caltrans, Digitraffic, data.gov.sg, TfL, Iceland's road
  administration and the City of Austin, with frame
  health checks. NASA GIBS satellite wide shots and drawn scenes fill the gaps,
  always labelled on screen.
* Works from a ComfyUI Manager install: `get_models.py` in the pack's folder fetches
  the voice, and ffmpeg and time zone data now come with the requirements. A new
  Windows computer had shown every local time in UTC.
* Fast by default: no AI video, no video model to download, and no GPU needed
  for the pictures. DMM Render's `video_model` starts on `fast (no AI)`; the AI
  models are still there to pick. Graphs saved before the picker get it too.
* Time passes in every shot. The satellite view is a film: the last 24 hours in
  10-minute pictures over the Americas and the eastern Pacific, one picture a day
  elsewhere. Cameras in Finland, California and Singapore show their own older
  pictures as a time-lapse. Other cameras show their live still over the drawn
  town. Drawn shots run through the last 24 hours with the real sun and the
  hourly weather. The clock on screen runs with the pictures.
* Drawing is shared between up to eight processes, so the globe opener takes
  about 4 seconds instead of 26.
* The script gives the temperature range of the last 24 hours.
* The turning globe no longer paints a wedge of open ocean as land for a few
  frames on the way to places such as the South Pacific islands.
* Single bad points in the open height data no longer draw needles on the
  horizon.
* Every report opens on the same globe, which turns and zooms down to a pin on
  the place, with the real day and night sides.
* Drawn scenes use the real streets, buildings, water and hills from open map
  data, with the real sun position and weather, almost anywhere on Earth.
* When the narration outlasts the shots, a flyover tours the real buildings and
  names the sights on the map, changing view about every nine seconds; before, the last frame froze.
* Satellite pictures and drawn scenes never go to a video model, which had put
  land, houses, faces and storm clouds into them. Only camera shots can, and it
  is no longer asked for people, which it had put on a motorway.
* Camera shots tell the video model which side of the road comes toward the
  camera, for countries that drive on the right and on the left; it had sent
  cars the wrong way up a motorway.
* Outside a time-lapse, the time on screen and in the narration is when the data
  was gathered, all the way through a report.
* Where there is no map to fly over, such as open sea, a wide satellite film or a
  moving sky and sea covers the rest of the narration.
* `8gb_lite` camera shots: cars keep their shape instead of melting into
  streaks. The picture is now 768x448, up from 512x288. Each clip is compared
  with the camera picture: if the scene changed, or nothing moves, the shot is a
  plain slow zoom of the real picture instead.
* The `video_model` picker also offers LTX-2.5 and the smaller LTX-Video 2B;
  `auto` picks the AI model for the tier.
* A camera shot that is only zoomed now says "slow zoom" on screen instead of
  "motion generated".
* Qwen3.5-4B now runs on 8 GB cards, through ComfyUI's own loader.
* The seed on DMM Script now reaches Qwen, so the same facts and seed give the
  same narration; the rewrite had drawn a random seed every time.
* Camera labels now say the motion is generated, and shots favour different
  camera spots over several views from one pole.
* On-screen text uses Noto Sans, so names like Reykjavík are spelled right.
* On-screen credits wrap instead of running off the picture.
* Script from the data in local units; optional Qwen3.5-4B rewrite guarded by a
  number check.
* Kokoro ONNX voice (28 English voices); a numpy music bed built from the
  weather replaces the v3.7 MIDI synth.
* DMM Gather has an `include_flights` switch: the flight feeds are
  non-commercial only.
* LTX-2.5 Distilled video for 16 and 24 GB cards; LTX-Video 0.9.8 2B for 8 GB.
* ffmpeg assembly with burned-in labels and credits, an audio and video length
  check, and a manifest without absolute paths.
* `scripts/dmm_provision.py` fetches every model, pinned by revision and
  SHA-256. The nodes never download anything. It finds models you already have
  in any folder ComfyUI is set up to use, and the nodes and the script both look
  in every usual Hugging Face cache folder.
* Example workflows per tier, a per-stage timing and VRAM log, and a GPU soak
  script.

Removed from v3.7: the Los Angeles-only camera registry, the MIDI synth, the
watchdog and healthcheck scripts, and every node input that took a URL or path.
