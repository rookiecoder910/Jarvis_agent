"""Session-local app context and Windows media transport for any registered player."""
import asyncio
import re
import time
from pathlib import PureWindowsPath

import ultron_policy
from ultron_task import Cancelled, strip_wake


def key(value):
    return re.sub(r"[^\w]", "", value.casefold().removesuffix(".exe"))


def identities(source):
    # Win32 executable or packaged FamilyName!ApplicationId.
    family, _, app = source.partition("!")
    return {key(source), key(family.split("_")[0]), key(app)} - {"", "app"}


async def sessions():
    from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager
    manager = await GlobalSystemMediaTransportControlsSessionManager.request_async()
    return list(manager.get_sessions())


METHODS = {"pause": "try_pause_async", "resume": "try_play_async",
           "next": "try_skip_next_async", "previous": "try_skip_previous_async"}


async def transport(action, target, cancel, preferred=""):
    players = await sessions()
    if target:
        players = [p for p in players if key(target) in identities(p.source_app_user_model_id)]
    elif preferred:
        recent = [p for p in players if key(preferred) in identities(p.source_app_user_model_id)]
        if recent:
            players = recent
        elif action != "status":
            return f"No active media session for {preferred}.", None
    if not players:
        return None, None
    if len(players) != 1:
        return "Several media sessions match. Please specify the player.", None
    player = players[0]
    source = player.source_app_user_model_id
    label = source.split("!")[0].removesuffix(".exe")
    state = player.get_playback_info().playback_status.name.lower()
    if action == "status":
        data = await player.try_get_media_properties_async()
        title = " — ".join(x for x in (data.title, data.artist) if x)
        return f"{label} is {state}." + (f" {title}" if title else ""), source
    wanted = {"pause": "paused", "resume": "playing"}.get(action)
    if state == wanted:
        return f"{label} is already {state}.", source
    if cancel.is_set():
        raise Cancelled("Stopped.")
    ultron_policy.require("media")
    if not wanted:
        data = await player.try_get_media_properties_async()
        previous = data.title, data.artist
        if cancel.is_set():
            raise Cancelled("Stopped.")
        ultron_policy.require("media")
    accepted = False
    if not wanted and target and source.lower().endswith(".exe"):
        import ultron_system as windows
        front = windows._foreground()
        if front and key(front["process"]) == key(source):
            from ultron_player_ui import PlayerUI
            import comtypes
            comtypes.CoInitialize()
            try:
                accepted = PlayerUI(front["hwnd"], cancel).transport_button(action)
            finally:
                comtypes.CoUninitialize()
    if not accepted:
        accepted = await getattr(player, METHODS[action])()
    if not accepted:
        return f"{label} did not accept {action}.", source
    if wanted:
        for _ in range(10):
            if player.get_playback_info().playback_status.name.lower() == wanted:
                return f"{label} is {wanted}.", source
            if cancel.is_set():
                break
            await asyncio.sleep(.1)
    else:
        for _ in range(15):
            if cancel.is_set():
                break
            await asyncio.sleep(.18)
            data = await player.try_get_media_properties_async()
            if data.title and (data.title, data.artist) != previous:
                return f"{label} switched to {data.title} — {data.artist}.", source
    return f"{label} accepted {action}. Playback change not verified.", source


class AppContext:
    def __init__(self):
        self.clear()

    def clear(self):
        self.app = self.player = ""
        self.until = self.player_until = 0

    def opened(self, name):
        self.app, self.until = name, time.monotonic() + 600
        if self.player and key(name) not in identities(self.player):
            self.player, self.player_until = "", 0

    def recent(self):
        return self.app if time.monotonic() < self.until else ""

    def play_title(self, text, run):
        match = re.fullmatch(r"play (.{1,100}?) (?:on|in) ([\w .+-]{1,48})", strip_wake(text), re.I)
        if not match or not ultron_policy.allows("media"):
            return None
        query, name = match.groups()
        title_request, sep, artist = query.partition(" by ")
        if not query.isprintable() or name.lower() in {"youtube", "the web"}:
            return None
        import ultron_system as windows
        import comtypes
        from ultron_player_ui import PlayerUI
        for _ in range(24 if self.recent().casefold() == name.casefold() else 1):
            players = asyncio.run(asyncio.wait_for(sessions(), 3))
            sources = [s.source_app_user_model_id for s in players if key(name) in identities(s.source_app_user_model_id)]
            if len(sources) == 1:
                break
            if run.cancel.wait(.45):
                raise Cancelled("Stopped.")
        else:
            return None
        matches = windows._match(name, windows._windows(), process_only=True)
        if len(matches) != 1:
            return None
        hwnd = matches[0]["hwnd"]
        with run.step("Focus player", "window"):
            if not windows._activate(hwnd):
                raise Cancelled("Could not focus the music player.")
        comtypes.CoInitialize()
        try:
            with run.step("Search player", "type"):
                run.activity("Searching music")
                player = PlayerUI(hwnd, run.cancel)
                player.search(title_request)
            with run.step("Play result", "media") as step:
                run.activity("Starting playback")
                player.play_result(query)
                for _ in range(16):
                    if run.cancel.wait(.4):
                        raise Cancelled("Stopped.")
                    reply, source = asyncio.run(asyncio.wait_for(transport("status", sources[0], run.cancel), 3))
                    if source and " is playing. " in reply:
                        title = reply.split(" is playing. ", 1)[1].split(" — ")[0]
                        if title.casefold() == title_request.casefold() and (not sep or artist.casefold() in reply.casefold()):
                            self.player, self.player_until = source, time.monotonic() + 600
                            step.verified("Matched the playing track")
                            return reply
                step.fail("Track did not match")
                return "Playback requested, but I could not verify the song."
        finally:
            comtypes.CoUninitialize()

    def media(self, text, run):
        ask = re.sub(r"^(?:please |now |then )+", "", strip_wake(text).lower()).rstrip(" .?!")
        direct = re.fullmatch(r"(pause|resume|unpause) (?!the |my |this |music$|song$|media$|track$|playback$|on |in )([\w .+-]+)", ask)
        if direct:
            ask = f"{direct[1]} on {direct[2]}"
        match = re.fullmatch(
            r"(pause|resume|unpause|next|previous|skip|play|what(?:'s| is) playing)"
            r"(?: (?:the |this |my )?(?:music|track|song|media|playback))?"
            r"(?: (?:on|in) ([\w .+-]+))?", ask)
        if not match:
            return self.play_title(text, run)
        action, app = match.groups()
        if action.startswith("what"):
            action = "status"
        action = {"unpause": "resume", "play": "resume", "skip": "next"}.get(action, action)
        if not app and time.monotonic() < self.player_until:
            app = self.player
        if not app and ask in ("next", "previous", "skip", "play") and self.recent():
            app = self.recent()
        if not app and ask in ("next", "previous", "skip", "play"):
            return None
        capability = "read" if action == "status" else "media"
        with run.step("Check playback" if action == "status" else "Control playback", capability) as step:
            run.activity("Checking playback" if action == "status" else "Controlling playback")
            try:
                reply, source = asyncio.run(asyncio.wait_for(transport(action, app, run.cancel, self.recent()), 5))
            except (OSError, ImportError, RuntimeError, TimeoutError, AttributeError) as exc:
                if isinstance(exc, (Cancelled, ultron_policy.Denied)):
                    raise
                step.fail("Media session unavailable")
                return "Could not verify the media session. No retry was sent."
            if source:
                self.player, self.player_until = source, time.monotonic() + 600
            if not reply:
                step.fail("No matching media session")
                return f"No active media session for {app}." if app else "No active media session found."
            return reply

    def screen_goal(self, text, brain, run):
        """Resolve a direct app action, preserving the whole request for the screen agent."""
        ask = re.sub(r"^(?:please |now |then )+", "", strip_wake(text), flags=re.I).strip()
        launch = re.fullmatch(r"(?:open|launch|start) (.{1,48}?) (?:and |then |and then )(play .+)", ask, re.I)
        named = re.fullmatch(r"(play .+?) (?:on|in|using) ([\w .+-]{1,48})", ask, re.I)
        follow = re.fullmatch(r"play (.+)", ask, re.I)
        contextual = re.fullmatch(r"(?:in|on) (?:that|the same) app[, ]+(.+)", ask, re.I)
        if contextual and self.recent():
            import ultron_control
            if not re.match(rf"^(?:{ultron_control._ACTION}|search|find)\b", contextual[1], re.I):
                return None
            name, goal = self.recent(), contextual[1]
        elif launch:
            name, goal = launch.groups()
        elif named:
            goal, name = named.groups()
        elif follow and self.recent():
            if not ultron_policy.allows("read"):
                return None
            try:
                active = asyncio.run(asyncio.wait_for(sessions(), 3))
            except (OSError, ImportError, RuntimeError, TimeoutError):
                return None
            if not any(key(self.recent()) in identities(p.source_app_user_model_id) for p in active):
                return None
            name, goal = self.recent(), ask
        else:
            return None
        if name.lower() in {"youtube", "the web"} or not goal.strip():
            return None
        row = brain.actions.apps.resolve(name)
        if not isinstance(row, dict):
            return None
        ultron_policy.require("freefall")
        if run.cancel.is_set():
            raise Cancelled("Stopped.")
        import ultron_system as windows
        target = row.get("target", "")
        process = PureWindowsPath(target).stem if target.lower().endswith(".exe") else row["name"]
        with run.step("Focus requested app", "window"):
            matches = windows._match(process, windows._windows(), process_only=True)
            if not matches:
                with run.step("Open requested app", "launch"):
                    if not brain.actions.app(row["name"]):
                        raise ValueError("Could not launch the requested app.")
                for _ in range(100):
                    if run.cancel.wait(.15):
                        raise Cancelled("Stopped.")
                    matches = windows._match(process, windows._windows(), process_only=True)
                    if matches:
                        break
            if len(matches) != 1 or not windows._activate(matches[0]["hwnd"]):
                raise ValueError("I couldn't verify a single target window. Bring the requested app to the front.")
        self.opened(row["name"])
        return (f"In the foreground {self.app} window only, {goal}. Use the app's search if needed. "
                "Do not switch apps or use the Start menu. Verify the result before reporting completion.")


def song_words(text):
    return set(re.findall(r"\w+", text.casefold())) - {"by", "the", "song", "official", "video", "audio", "lyrics"}


def video_result(page, query):
    """Only consider ordinary YouTube results, never ads or page-provided URLs."""
    import json
    marker = re.search(r'var ytInitialData\s*=\s*', page)
    if not marker:
        return None
    data, _ = json.JSONDecoder().raw_decode(page, marker.end())
    sections = data["contents"]["twoColumnSearchResultsRenderer"]["primaryContents"]["sectionListRenderer"]
    words = song_words(query)
    for section in sections["contents"]:
        for item in section.get("itemSectionRenderer", {}).get("contents", []):
            video = item.get("videoRenderer", {})
            code = video.get("videoId", "")
            title = "".join(r.get("text", "") for r in video.get("title", {}).get("runs", []))
            owner = "".join(r.get("text", "") for r in video.get("ownerText", {}).get("runs", []))
            if (re.fullmatch(r"[\w-]{11}", code, re.ASCII) and title and words
                    and words <= song_words(title + " " + owner)):
                return code, title
    return None


async def confirm_video(title, cancel):
    words = song_words(title)
    for _ in range(24):
        if cancel.is_set():
            return None
        for session in await sessions():
            if session.get_playback_info().playback_status.name.lower() != "playing":
                continue
            props = await session.try_get_media_properties_async()
            if words and words <= song_words(f"{props.title} {props.artist}"):
                return session.source_app_user_model_id
        await asyncio.sleep(.5)
    return None


def play_youtube(brain, query):
    import requests
    ultron_policy.require("media")
    ultron_policy.require("navigate")
    ultron_policy.require_network("web")
    query = re.sub(r"^(?:the song|a song|song)\s+", "", query, flags=re.I)
    try:
        response = requests.get("https://www.youtube.com/results", params={"search_query": query},
                                timeout=(4, 8))
        response.raise_for_status()
        result = video_result(response.text, query)
    except (requests.RequestException, KeyError, TypeError, ValueError, AttributeError):
        result = None
    if brain._cancel.is_set():
        return "Playback cancelled."
    if not result:
        brain.actions.youtube(query)
        return "I opened YouTube search because I couldn't verify a matching video. Playback hasn't been confirmed."
    code, title = result
    brain.actions.open_url("https://www.youtube.com/watch?v=" + code + "&autoplay=1")
    try:
        source = asyncio.run(asyncio.wait_for(confirm_video(title, brain._cancel), 15))
    except (ImportError, RuntimeError, TimeoutError, OSError):
        source = None
    if source:
        context = brain.workflows.apps
        context.player, context.player_until = source, time.monotonic() + 600
        return f"Playing {title}."
    return f"I opened {title}, but couldn't verify playback. Check the browser player."
