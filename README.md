# Album Audiobooks for Music Assistant

Streaming services publish many audiobooks and audio dramas as ordinary music albums. In Music
Assistant such an album plays as a queue of songs: it is missing from the Audiobooks view and from
Continue Listening, has no chapters, and its position is lost as soon as something else plays.

Album Audiobooks is a Music Assistant music provider that turns albums you mark into native
audiobooks. It needs no change to Music Assistant itself and installs no Python packages.

## Features

- Marked albums appear under Audiobooks and in Continue Listening, with one progress bar for the
  whole book and one chapter per track.
- Takes its albums from the music sources connected to Music Assistant, such as local files or
  a streaming service. Local files and Tidal have been tested so far; see
  [Tested with](#tested-with). Each track is decoded by Music Assistant through its own source
  account and handed to the player as one continuous stream. No audio is written to disk.
- Resume overlap: when you continue a book, playback starts a few seconds before the point where
  you stopped, either a fixed amount or depending on how long the pause was, optionally snapped
  to the start of a chapter. Pausing again inside that overlap does not move your saved position
  backwards.
- Track lengths are measured while tracks play to their end. Once the measured lengths move the
  book's total or a chapter boundary by a whole second, the provider corrects the library entry
  the next time you pause or stop.
- Several instances, one per listener, each with its own playlist, settings and saved progress.

## Marking albums

> **One Track** to rule them all, **One Track** to find them,\
> **One Track** to bring them all, and in Music Assistant bind them.

Two ways, which can be combined:

- **Playlist.** Put **one track** of each album into the `Audiobooks` playlist in Music Assistant.
  Track 1 of the edition you want is a good choice. Album Audiobooks uses that track to find the
  album and shows the full book under **Audiobooks**, with one chapter per album track.
  To use a different playlist, set its name or URI in [setup](#setup-and-settings).
  Names are matched without regard to case. If several playlists share a name, a playlist of
  Music Assistant's built-in provider wins.
- **Album URIs.** List album URIs directly, for example `tidal--abc123://album/12345` or
  `library://album/42`. The setup form field is a single line, so separate several URIs with
  commas there. Line breaks are accepted as separators too, but only a value sent through Music
  Assistant's API can contain them.

On Music Assistant servers with provider menu actions, open an album's **⋯** menu and choose
**Album Audiobooks → Add to Audiobooks**. This adds track 1 from the first disc to the editable
Music Assistant library playlist configured for that provider instance. If any track from the
album is already in that playlist, the action leaves it as it is.

To remove a book from the playlist selection, remove all playlist tracks from that album.
Music Assistant playlist changes request an audiobook sync about two seconds later. If a sync
is already running, one more follows when it is done. A missing or empty playlist contributes
no audiobooks. If you edit a playlist in a streaming app, see
[when external playlist changes sync](#behaviour-of-music-assistant-21014-worth-knowing).

Renaming a playlist that the instance finds by name is the same as deleting it: the sync that
follows removes all its audiobooks, until you enter the new name under **Reconfigure**. A
playlist entered as a URI keeps its audiobooks when it is renamed.

## Installation (Marketplace)

On Music Assistant 2.11, sign in as an administrator, open **Marketplace**, and enable the
**Community catalog**. Find **Album Audiobooks** and install it. Then add it as a music source
and select your playlist in [setup](#setup-and-settings).
[Community catalog entry](https://github.com/music-assistant/community-catalog/blob/main/providers/album_audiobooks/provider.json)

After installing from the Marketplace, update Album Audiobooks there. New releases appear after
the [catalog checks for your server's channel](https://github.com/music-assistant/community-catalog#releasing-updates)
pass.

## Installation (Docker, including Synology)

For Music Assistant 2.10, mount this repository's `album_audiobooks` folder into the server's
provider directory. The example uses the `latest` image and assumes its Python path is
`python3.14`. See [Tested with](#tested-with) for the versions tested with this setup.

Test on a disposable container on your computer first, then on the NAS. A minimal service
definition:

```yaml
services:
  music-assistant:
    image: ghcr.io/music-assistant/server:latest
    restart: unless-stopped
    volumes:
      - ./data:/data
      - ./album_audiobooks:/app/venv/lib/python3.14/site-packages/music_assistant/providers/album_audiobooks:ro
```

On a Synology NAS, add the second volume line to the `compose.yaml` of your existing Music
Assistant container and keep the rest of your service definition as it is. Copy the
`album_audiobooks` folder next to the `compose.yaml` and recreate the container.

The mount is read-only: the provider never writes into its own folder. Its state lives in Music
Assistant's data directory (`/data` in the container), in
`/data/album_audiobooks/<instance id>.json`, so it survives image updates.

If you change to an image with a different Python version, update the mount path to match.
Keep the data directory and provider instance to retain saved progress.

## Setup and settings

When you add **Album Audiobooks** as a music source, the setup asks which albums to include:

| Setting | Meaning |
|---|---|
| Audiobook playlist | Playlist name or URI whose albums become audiobooks (default `Audiobooks`). Leave empty to use album URIs only. |
| Album URIs | Album URIs to include directly. Invalid URIs are rejected in the form. |
| Source provider instance ID | Optional. Resolve albums only through this provider instance, for example one of several Tidal accounts. |

To change them later, use **Reconfigure** on the provider. Music Assistant then reloads the
provider, and its audiobooks are synced again shortly after the reload.

The **runtime settings** are on the provider's options page (**Configure**). Changes take effect on
the next resume without a reload:

| Setting | Default | Range | Meaning |
|---|---|---|---|
| Resume rewind mode | Adaptive | Off, Fixed, Adaptive | How far playback goes back when you continue a book. |
| Fixed rewind overlap | 10 s | 0–60 s | Used in Fixed mode. |
| Short / medium / long pause rewind (advanced) | 3 / 10 / 20 s | 0–30 / 0–60 / 0–120 s | Used in Adaptive mode for pauses under 2 minutes, under 1 hour, and of 1 hour or more. |
| Snap to chapter start | On | | Moves the resume point to a chapter start when it lies close to one. Unavailable in Off mode. |
| Chapter snap window (advanced) | 5 s | 0–30 s | How close to a chapter start the resume point has to be for snapping. |

With the mode set to Off, playback continues at the second where you stopped and no chapter
snapping happens.

## Households with several listeners

Give every listener an instance of their own:

1. Create one Album Audiobooks instance per listener, each bound to its own playlist name
   (for example `Audiobooks Max` and `Audiobooks Lena`) instead of everyone sharing `Audiobooks`.
2. In Music Assistant's user management, restrict **every** listening account, including an
   administrator who also listens, to their own Album Audiobooks instance: of the Album
   Audiobooks instances, the user's provider filter lists only their own. It may also list the
   music sources and Music Assistant's built-in provider, which holds the playlists created in
   Music Assistant, so the listener can browse albums and edit their playlist. Which books an
   instance syncs does not depend on the filter of the user who starts the sync. For a user
   without a provider filter, Music Assistant reports playback to every instance that holds the
   book and takes the resume point from whichever instance answers first, so progress mixes
   between listeners.
3. With a service that allows one stream per account, listening at the same time needs one
   account per listener. In Music Assistant 2.10.14 that applies to Tidal and Apple Music, and to
   Spotify with the Soloist playback backend. A playing audiobook keeps the stream slot of its
   account for the whole book, not only for one track: Music Assistant reads the stream ahead
   into its buffer while the book plays and keeps it open for about five minutes into a pause. A
   second stream on the same account, another audiobook or music on another player, then fails
   with a stream limit error, and if another stream takes the slot at a chapter boundary, the
   playing book stops after five seconds. This follows from the 2.10.14 source and has not been
   tested with a streaming account.

Each instance keeps its own catalog and its own state file. If two instances contain the very same
album, Music Assistant merges them into one library entry that carries both instances. Saved
progress and the resume point stay separate per user. Library fields such as favorite, edited
metadata, duration and chapters belong to that shared entry and are the same for both users;
this is how Music Assistant treats any item available from more than one source.

## Behaviour of Music Assistant 2.10.14 worth knowing

- **Resume overlap applies when playback is started on the book**: from Continue Listening, the
  play button of the audiobook, or Home Assistant's `music_assistant.play_media`.
- **Choosing a chapter** in the chapter list skips the resume calculation. Music Assistant
  subtracts 500 ms from the chapter start and rounds down to whole seconds. Once every track
  before the chapter has played to its end once, chapter starts are whole seconds rounded from
  the measured track lengths, so playback begins up to about two seconds before the chapter's
  first track, never after it; tests on 2.10.14 measured 0.6 to 1.5 s. Before that, chapter
  starts are sums of the whole-second track lengths the source reports. For a chapter that
  starts at second 62 of the book or later this adds at most the rounding of the previous
  track, because the provider then maps the position onto its own track boundaries. For an
  earlier chapter Music Assistant seeks in real audio time, so the shortfall of every track
  before the chapter adds up: in a test with eight tracks of 4.9 s, choosing the eighth chapter started playback
  at least 7.3 s and two tracks early.
- **Pressing play on a player whose queue is still parked on the book** continues from the
  position the queue remembered and does not ask this provider; the resume overlap does not
  apply. Start the book again from Continue Listening or the audiobook view to get it.
- **Gaps between tracks:** before each track the provider asks the source for fresh stream
  details. If no audio arrives for 20 seconds (`STREAM_STALL_TIMEOUT`), Music Assistant ends the
  stream with a "source stalled" error. The provider itself never skips a track that fails.
- **Playlist edits made in a streaming app** (for example in the Tidal app) send no event to Music
  Assistant. They reach this provider with its next library sync, which Music Assistant schedules
  every 12 hours by default, or when you start a sync by hand.
- **A source that is offline at startup** does not remove books: the sync is postponed, nothing is
  deleted from the library, and the provider syncs again as soon as the missing provider is
  loaded.
- **An entry that can never be resolved**, such as an album the service removed, a track
  without an album, a track of a provider you deleted, or text that is not a URI, is skipped
  with a warning in the log. The exception is a deleted provider with a second instance of the
  same kind still configured (for example two accounts of one service): Music Assistant then
  hands out the playlist entry as a track of that other instance, without a warning, and the
  book continues on it. It does not stop books that left the playlist from being removed.
  A temporary error of a source, on the other hand, keeps all books for that sync. A configured
  playlist URI that no longer resolves counts as an empty playlist: the sync removes all books
  that came from it.
- **A deleted source provider** is not waited for: the next sync drops its books from the
  instance. Adding the same account again gives it a new instance ID, so its albums become new
  books; the saved progress of the old books stays in the state file but is not carried over.
  Music Assistant's own play history can still continue such a book where it matches the new
  one to the old library entry by title and author; the resume overlap applies again once
  the new book has been played. A provider that is only disabled or fails to load counts as
  offline and holds back deletions.
- **Search** only looks at this instance's own audiobooks. It never searches a streaming
  service's catalog.
- **Texts are English only.** Music Assistant 2.10.14 translates only from its own compiled
  translation files and never reads the `strings.json` or `translations/` of a mounted provider.
  The setup and options forms show the English labels and descriptions the provider sets itself,
  also in a German interface, and a form error appears as its code, for example
  `invalid_album_uris`.

## Tested with

- Music Assistant 2.10.14, the `latest` image of 27 November 2026, in a local Docker container,
  with a Snapcast player and local files through `filesystem_local`, with one instance that
  imports into the library and one that does not. Tested were sync from a playlist and from
  album URIs, chapters, playback across tracks, resume with rewind and chapter snapping,
  measuring and correcting track lengths, reconfiguring, restarts, and two listeners with their
  own instance and provider filter.
- Music Assistant 2.11.0b12, a `beta` image, in a local Docker container, with a Snapcast player
  and local files through `filesystem_local`. Tested were setup, sync from a playlist, chapters,
  playback across a track change, pause and resume, a seek of more than 60 seconds, a book played
  to its end, reconfiguring, and restarts. Two listeners and a source that is removed were not
  repeated on 2.11.
- Music Assistant 2.11.0b14, a `beta` image, on a Synology NAS, with Tidal and the web player.
  Tested were sync of 15 albums from a Music Assistant playlist, starting two books, seeking,
  streaming across track changes, and saving the position of both books. The runs were short.

With Tidal, resuming after a pause of more than five minutes, two players at the same time and a
book played to its end are untested. The other streaming services (Spotify, Qobuz, Apple Music,
Deezer) are untested altogether. Before relying on one, check with a real account: a book
playing across a track change, a seek of more than 60 seconds, resuming after a pause of more
than five minutes, and two players at the same time.

## Development

```bash
uv sync
uv run ruff check --no-fix .
uv run ruff format --check .
uv run mypy
uv run codespell
uv run pytest
```

The development environment pins Music Assistant 2.10.14 so tests run against the server code the
provider targets.

## License

Apache-2.0, see [LICENSE](LICENSE).
