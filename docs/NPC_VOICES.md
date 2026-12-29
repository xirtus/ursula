# Talking voices for a game's people

One command trains the talking model, picks a cast of different people, lets each one read
lines nobody recorded, and listens back:

```sh
bash scripts/train_npc_voices.sh
```

It runs on an Apple silicon Mac or on a Linux box with an NVIDIA card, keeps everything in
`~/ursula-npc-voices`, and carries on where it stopped when you start it again.
`REHEARSE=1` in front makes a tiny run first that proves every step works on that machine.

## What it uses

| What | Licence |
|---|---|
| VCTK, LibriTTS-R (the people) | CC BY 4.0: fine in a game that is sold, with credit |
| CMU Pronouncing Dictionary (how words are said) | BSD style, `python/data/cmudict.LICENSE` |
| PocketSphinx (finds each sound in a clip) | MIT and BSD |
| Whisper (only listens during the check) | MIT |

`cast/CREDITS.md` is written for the game's credits. The `mms_fa` aligner is still there but
is not used here: its weights are CC BY-NC.

## Why earlier runs could not be understood

1. **Wrong sounds.** The trainer knew 157 words and spelled out the rest, so "police" was
   taught as P AA L IH S. In 147 words of ordinary NPC talk, 31% had at least one wrong
   sound. Words now come from a dictionary of 134,000 words (`python/talk_lexicon.py`).
2. **Sounds in the wrong place.** Only words were found in the recording; the sounds inside
   a word were shared out by rule of thumb. `--aligner sphinx` finds each sound.
3. **Rhythm at the wrong speed.** The model that decides length and pitch was trained on
   5 ms frames but is asked to speak one sound at a time. It now trains the way it is used
   (`--tokens phone`).
4. **Collections instead of people.** The speaker model grouped clips by folder, and the
   fetcher puts all of VCTK in one folder, so it learned VCTK against LibriTTS-R. It now
   groups by person.

The old pass mark (`mel_l1 <= 0.45`) measures distance to one recording, not whether the
words come across: the rehearsal model below fails it and is still understood. The check
here counts words instead.

## Rehearsal

Two small models were trained for the same 1,600 steps on 12 practice voices made by a
speech program, one with the old way of writing down the sounds and one with the new. A
recogniser that chooses between a few possible words at each place counted what it misheard:

| | Old way | New way |
|---|---|---|
| Sounds written at the right moment | 48% | 73% |
| Misheard, new sentences from practised words | 12.9% | 1.8% |
| Misheard, words never practised | 22.7% | 2.5% |

Those lines borrowed their pitch and timing from a recording. From plain text alone, 8 of 8
voices passed the check, with 4.0% misheard and each one closest to itself.

This was practice speech with a small vocabulary. It shows the steps work and that the
causes above are real. It does not show how real voices will sound: only the real run does.

## The check

`scripts/npc_voices.py check` fails a voice when more than 10% of its words are misheard,
when it sounds more like another voice of the cast than like itself, or when a take is
clipped, too quiet, or has a long gap. Failed voices stay in the report by name.

## Into a game

`say` writes each line as a sound file with the times of its sounds beside it, and names the
voices by their pitch in `voices.json`. Foreplay lists what its people can say, one sentence to
a line, and takes the folder as it is:

```sh
# in Foreplay
cargo run -p foreplay-eris --example sentences > sentences.txt
# here: sixteen voices are enough for sixteen people
python3 scripts/npc_voices.py say --cast cast/npc_voices.json --prosody-bin ... --flow-ckpt ... \
    --zero-f0ve --voices 16 --lines sentences.txt --out town-voices
# in Foreplay
FP_VOICES=town-voices cargo run --release -p foreplay-showcase
```
