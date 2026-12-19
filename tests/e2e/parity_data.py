"""The parity test's haystack and questions: about 30 small invented chats and 30 fixed queries, all generated from index arithmetic (no randomness, no real data).

Chats come in ten topics. A topic has six things the person says and six things the assistant says; chat i takes them in a rotation, so topics repeat across chats and some
sentences recur (a tie for the meaning search: equal texts have equal vectors). Every chat ends with the same two stock lines. Message ids are hashes, so their order says nothing
about the order of the chats or the times (a tie broken by id would then differ from one broken by chat and time). Chat times are shuffled against the chat names for the same reason.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

BASE_TIME = 1_700_000_000
CHATS = 30
WORKSPACES = ("w1", "w2")  # chat i is in w2 when i % 5 == 4, else w1: 24 and 6 chats

TOPICS: dict[str, tuple[list[str], list[str]]] = {
    "cars": (["my car needs new tires", "the automobile was serviced yesterday", "which garage fixes brakes quickly", "the engine light is on again", "I want to sell the old truck", "how often should the oil be changed"],
             ["book the garage for friday morning", "brakes and tires are covered by the service plan", "change the oil every ten thousand kilometres", "a blinking engine light means stop driving", "the truck is worth little without new tires", "the dealer can inspect the engine today"]),
    "cooking": (["I need a recipe for fresh pasta", "the sauce tastes too sour", "how long should the bread rise", "what can replace butter in the cake", "my oven runs too hot", "we are cooking dinner for eight guests"],
                ["knead the pasta dough for ten minutes", "add a pinch of sugar to the sour sauce", "bread rises for two hours in a warm kitchen", "olive oil can replace butter in the cake", "lower the oven by twenty degrees", "a roast and pasta feed eight guests easily"]),
    "travel": (["plan a trip to Lisbon in spring", "which hotel is near the station", "do I need a visa for Japan", "the flight was moved to Tuesday", "pack light for the mountain hike", "find a cheap train to Vienna"],
               ["Lisbon in spring is mild and not crowded", "the hotel by the station has free breakfast", "a visa is not needed for short stays in Japan", "the new Tuesday flight leaves at nine", "a light backpack and good boots are enough for the hike", "the night train to Vienna is cheap and slow"]),
    "garden": (["the tomato plants look yellow", "when should the roses be pruned", "I want a small herb garden", "slugs ate the lettuce again", "build a raised bed for beans", "water the lawn in the evening"],
               ["yellow tomato leaves mean too little nitrogen", "prune roses in early spring before new growth", "basil and mint grow well in a sunny herb garden", "beer traps keep slugs away from lettuce", "a raised bed of untreated wood suits beans", "evening watering lets the lawn drink before the sun"]),
    "music": (["teach me the chords of a blues song", "my guitar strings keep breaking", "which piano is good for a beginner", "the drummer plays too loud", "record a song at home", "what key suits my singing voice"],
              ["a twelve bar blues uses three chords", "new strings of lighter gauge break less often", "a digital piano with weighted keys suits a beginner", "ask the drummer to use softer sticks", "a quiet room and one microphone record a song well", "find the key where the song feels comfortable"]),
    "health": (["I sleep badly after coffee", "my knee hurts when I run", "how much water is enough", "a headache every afternoon", "start walking every morning", "the doctor wants a blood test"],
               ["coffee after noon can cost you sleep", "rest the knee and run on soft ground", "two litres of water a day is a fair start", "afternoon headaches often follow too little water", "a morning walk builds the habit slowly", "a blood test needs fasting for eight hours"]),
    "money": (["compare two savings accounts", "my tax form is due soon", "how do I track monthly spending", "is renting cheaper than a mortgage", "split the bill with friends", "set a budget for the holidays"],
              ["the account with the higher interest rate wins", "the tax form is due at the end of the month", "a simple spreadsheet tracks monthly spending well", "renting is cheaper for a short stay than a mortgage", "an app can split the bill between friends", "set the holiday budget before you book anything"]),
    "pets": (["my dog pulls on the leash", "the cat refuses the new food", "how often should the puppy eat", "the fish tank looks cloudy", "train the parrot to talk", "a vet visit for the rabbit"],
             ["reward the dog for walking beside you", "mix the new cat food slowly with the old", "a puppy eats three times a day", "a cloudy fish tank needs a partial water change", "the parrot repeats words you say often", "book the vet for the rabbit this week"]),
    "code": (["the build fails on the test step", "how do I undo the last commit", "this function is too slow", "rename the variable everywhere", "write a test for the parser", "the server returns an empty list"],
             ["read the test log to find the failing step", "a soft reset undoes the last commit and keeps the files", "profile the function before you change it", "an editor can rename the variable in every file", "a parser test needs one good and one broken input", "check the query before the server returns the list"]),
    "weather": (["will it rain on Saturday", "the wind was strong last night", "is it safe to hike in the snow", "why is the summer so humid", "the storm broke a window", "pack an umbrella for the trip"],
                ["rain is likely on Saturday afternoon", "strong wind is expected again tonight", "snow hiking is safe with the right boots and a map", "humid summers come from warm moist air", "tape the broken window until the glass arrives", "an umbrella and a light coat will do for the trip"]),
}
TOPIC_NAMES = list(TOPICS)
STOCK = ("Sure, noted.", "Thanks, that is all for now.")  # the same words in every chat: equal vectors, a tie of the meaning search


@dataclass(frozen=True)
class Turn:
    id: str
    role: str
    text: str
    timestamp: int


@dataclass(frozen=True)
class Chat:
    id: str
    name: str
    workspace: str
    topic: str
    turns: list[Turn] = field(default_factory=list)


def message_id(conv: str, n: int) -> str:
    return "m" + hashlib.sha1(f"{conv}/{n}".encode()).hexdigest()[:12]


def make_chats() -> list[Chat]:
    chats: list[Chat] = []
    for i in range(CHATS):
        topic = TOPIC_NAMES[i % len(TOPIC_NAMES)]
        said, answered = TOPICS[topic]
        conv = f"chat-{i:02d}"
        start = BASE_TIME + ((i * 7) % CHATS) * 1000  # the times are not in the order of the names
        lines: list[tuple[str, str]] = []
        for t in range(10 if i == 0 else 2 + i % 3):  # two to four exchanges; chat-00 has ten (more notebook pages than the top 8)
            lines += [("user", said[(i + 2 * t) % 6]), ("assistant", answered[(i + 2 * t + (i // 6)) % 6])]
        lines += [("user", STOCK[0]), ("assistant", STOCK[1])]
        turns = [Turn(message_id(conv, n), role, text, start + 10 * n) for n, (role, text) in enumerate(lines)]
        chats.append(Chat(conv, f"{topic} {i}", WORKSPACES[1] if i % 5 == 4 else WORKSPACES[0], topic, turns))
    return chats


@dataclass(frozen=True)
class Query:
    kind: str  # exact | shared | nohit | tie | scope | window | limit | notebook
    route: str  # "messages" or "notebook"
    params: dict[str, str]

    def label(self) -> str:
        return f"{self.kind}:{self.route}:" + "&".join(f"{k}={v}" for k, v in self.params.items())


def m(kind: str, **params: str) -> Query:
    return Query(kind, "messages", params)


def nb(kind: str, conv: str, q: str) -> Query:
    return Query(kind, "notebook", {"conv": conv, "q": q})


def make_queries() -> list[Query]:
    lo, mid, hi = BASE_TIME + 5_000, BASE_TIME + 14_000, BASE_TIME + 22_000
    return [
        # exact words: the word search finds them, the meaning search agrees or adds neighbours
        m("exact", q="tires", limit="8"), m("exact", q="pasta", limit="8"), m("exact", q="Lisbon", limit="8"), m("exact", q="tomato", limit="8"), m("exact", q="blues", limit="8"),
        # shared tokens: some words in common with the texts, the rest not (a paraphrase to the hash model); the word search may find little or nothing
        m("shared", q="automobile tires serviced", limit="8"), m("shared", q="dinner pasta sauce guests", limit="8"), m("shared", q="cheap night train", limit="8"),
        m("shared", q="garden beans bed wood", limit="8"), m("shared", q="sleep coffee noon water", limit="8"),
        # no hit: no word of the question is in any text, the word list is empty and the meaning list ranks everything
        m("nohit", q="zyzzyva quokka", limit="8"), m("nohit", q="xylophone", limit="8"), m("nohit", q="qqqq wwww", limit="100"),
        # tie-prone: words in many chats (the stock lines, the same sentence repeated), so equal vectors and equal word scores
        m("tie", q="noted", limit="30"), m("tie", q="thanks", limit="8"), m("tie", q="sure noted thanks", limit="50"), m("tie", q="the", limit="50"),
        # scope: the asking chat's workspace, and a list of chats
        m("scope", q="tires", scope="chat-00", limit="8"), m("scope", q="plan trip", scope="chat-04", limit="8"), m("scope", q="doctor test", conv="chat-05,chat-15,chat-25", limit="8"),
        m("scope", q="dog cat", conv="chat-07", limit="8"),
        # from and to (times, `to` exclusive)
        m("window", q="the", **{"from": str(mid)}, limit="8"), m("window", q="car engine", to=str(mid), limit="8"), m("window", q="song", **{"from": str(lo), "to": str(hi)}, limit="8"),
        # limit: the default (20), a small one, and one past the depth of 50
        m("limit", q="recipe oven"), m("limit", q="water", limit="3"), m("limit", q="zyzzyva", limit="100"),
        # the notebook route (pages of one chat, top 8)
        nb("notebook", "chat-00", "tires brakes"), nb("notebook", "chat-11", "noted"), nb("notebook", "chat-22", "zyzzyva"),
    ]
