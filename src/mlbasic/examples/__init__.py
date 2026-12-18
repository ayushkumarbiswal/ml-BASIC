"""Bundled example datasets: ml.data.example("loans").

Real data (CC BY 4.0, credited in their files): iris, digits.
Everything else is synthetic: generated here from stated rules with ml's own
Chance numbers, so it is the same on every computer. Synthetic data is
labelled as such; its rules are written below so a learner can compare
what a model finds with what is really there.

Stage 1: no imports, except the sound clips, which use math.sin (stage 2).
"""

from ..chance import Chance
from ..data import Shown
from ..records import Record

CITIES = ["Bhubaneswar", "Cuttack", "Puri", "Rourkela"]


def _date(offset, year=2023):
    """The date offset days after 1 January of year, as text such as "2023-03-05"."""
    month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    while True:
        leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        length = 366 if leap else 365
        if offset < length:
            break
        offset -= length
        year += 1
    month = 0
    while True:
        days = month_days[month] + (1 if month == 1 and leap else 0)
        if offset < days:
            break
        offset -= days
        month += 1
    return f"{year}-{month + 1:02d}-{offset + 1:02d}"


def loans(count=500, seed=7):
    """Synthetic loan applications. Rule: approved when
    income/1000 - 1.6 x debt/1000 + 1.2 x years_employed > 40, with 6% of answers flipped."""
    chance = Chance(seed)
    rows = []
    for number in range(1, count + 1):
        income = (15000 + chance.below(135001)) // 100 * 100
        debt = chance.below(60001) // 100 * 100
        years = chance.below(31)
        city = chance.pick(CITIES)
        score = income / 1000 - 1.6 * debt / 1000 + 1.2 * years
        approved = "yes" if score > 40 else "no"
        if chance.fraction() < 0.06:
            approved = "no" if approved == "yes" else "yes"
        rows.append(
            Record(applicant=number, income=income, debt=debt, years_employed=years, city=city, approved=approved)
        )
    return rows


def houses(count=400, seed=11):
    """Synthetic house sales, prices in lakh rupees. Rule: price = 5 + 0.04 x area_sqft + 3 x rooms
    - 0.3 x age_years + a city amount + 0.004 x days since 2023-01-01 + noise of up to 6 either way."""
    chance = Chance(seed)
    bonus = {"Bhubaneswar": 10, "Cuttack": 6, "Puri": 4, "Rourkela": 3}
    rows = []
    for _ in range(count):
        area = 400 + chance.below(2601)
        rooms = min(6, 1 + area // 700 + chance.below(2))
        age = chance.below(41)
        city = chance.pick(CITIES)
        offset = chance.below(1277)
        noise = (chance.fraction() - 0.5) * 12
        price = 5 + 0.04 * area + 3 * rooms - 0.3 * age + bonus[city] + 0.004 * offset + noise
        rows.append(
            Record(
                area_sqft=area, rooms=rooms, age_years=age, city=city, sold_on=_date(offset), price_lakh=round(price, 1)
            )
        )
    return rows


def fruit(count=300, seed=5):
    """Synthetic mango colours (average red, green, blue of a photo, 0 to 255).
    Ripe: red 170-255, green 130-210, blue 20-80. Unripe: red 60-180, green 140-230, blue 30-90."""
    chance = Chance(seed)
    rows = []
    for _ in range(count):
        if chance.fraction() < 0.5:
            rows.append(
                Record(
                    red=170 + chance.below(86), green=130 + chance.below(81), blue=20 + chance.below(61), kind="ripe"
                )
            )
        else:
            rows.append(
                Record(
                    red=60 + chance.below(121), green=140 + chance.below(91), blue=30 + chance.below(61), kind="unripe"
                )
            )
    return rows


SPAM = [
    "Congratulations! You have won a {prize}. Call {number} now to claim it",
    "URGENT: your bank account will be blocked today. Click {link} to verify",
    "Get {percent}% off on {item} today only. Reply YES to order",
    "You are selected for a free {prize}. Send your bank details to claim",
    "Win cash prizes every day! Text WIN to {number}",
    "Instant loan approved, no documents needed. Call {number} now",
    "Your KYC has expired. Update now at {link} or your card will be blocked",
    "Free recharge of Rs {amount} for you. Click {link} to get it",
]
NORMAL = [
    "Are we meeting at {time} today?",
    "Please bring the {item} when you come home",
    "Happy birthday {name}! Have a wonderful day",
    "The class has moved to {time} tomorrow",
    "Can you send me the notes for {subject}?",
    "I reached the station, will call you in a while",
    "Dinner is ready, come down",
    "Did you pay the electricity bill this month?",
    "Are you free at {time}? Let us go for a walk",
    "{name}, the meeting is moved to {day}",
    "Got the {item}, it cost Rs {amount}",
    "Call me when you are free",
]
FILL = {
    "prize": ["phone", "car", "holiday trip", "gift card", "laptop"],
    "number": ["9876543210", "1800123456", "9000012345"],
    "link": ["bit.ly/claim-now", "verify-account.example", "free-offer.example"],
    "percent": ["50", "70", "90"],
    "item": ["shoes", "headphones", "milk", "bread", "medicine", "charger"],
    "amount": ["100", "250", "499", "60"],
    "time": ["5 pm", "10 am", "7 pm", "noon"],
    "name": ["Asha", "Ravi", "Priya", "Arjun", "Meera"],
    "subject": ["maths", "physics", "chemistry", "history"],
    "day": ["Monday", "Friday", "Sunday"],
}


def _fill(template, chance):
    text = template
    for key, options in FILL.items():
        while "{" + key + "}" in text:
            text = text.replace("{" + key + "}", chance.pick(options), 1)
    return text


def messages(count=300, seed=3):
    """Synthetic text messages, about a third spam, made from templates."""
    chance = Chance(seed)
    rows = []
    for _ in range(count):
        if chance.fraction() < 0.35:
            rows.append(Record(text=_fill(chance.pick(SPAM), chance), label="spam"))
        else:
            rows.append(Record(text=_fill(chance.pick(NORMAL), chance), label="normal"))
    return rows


LANGUAGES = [
    ("My name is Ram", "English"),
    ("The weather is nice today", "English"),
    ("I am going to school", "English"),
    ("This book is very good", "English"),
    ("Will you have tea", "English"),
    ("We will go to the market tomorrow", "English"),
    ("The water is cold", "English"),
    ("I am hungry", "English"),
    ("The children are playing", "English"),
    ("He is my friend", "English"),
    ("मेरा नाम राम है", "Hindi"),
    ("आज मौसम अच्छा है", "Hindi"),
    ("मैं स्कूल जा रहा हूँ", "Hindi"),
    ("यह किताब बहुत अच्छी है", "Hindi"),
    ("क्या आप चाय पिएंगे", "Hindi"),
    ("हम कल बाज़ार जाएंगे", "Hindi"),
    ("पानी ठंडा है", "Hindi"),
    ("मुझे भूख लगी है", "Hindi"),
    ("बच्चे खेल रहे हैं", "Hindi"),
    ("वह मेरा दोस्त है", "Hindi"),
    ("ମୋ ନାମ ରାମ", "Odia"),
    ("ଆଜି ପାଗ ଭଲ ଅଛି", "Odia"),
    ("ମୁଁ ସ୍କୁଲ ଯାଉଛି", "Odia"),
    ("ଏହି ବହି ବହୁତ ଭଲ", "Odia"),
    ("ଆପଣ ଚା ପିଇବେ କି", "Odia"),
    ("ଆମେ କାଲି ବଜାର ଯିବୁ", "Odia"),
    ("ପାଣି ଥଣ୍ଡା ଅଛି", "Odia"),
    ("ମୋତେ ଭୋକ ଲାଗୁଛି", "Odia"),
    ("ପିଲାମାନେ ଖେଳୁଛନ୍ତି", "Odia"),
    ("ସେ ମୋର ସାଙ୍ଗ", "Odia"),
]


def languages():
    """Thirty short everyday sentences in English, Hindi and Odia, ten of each."""
    return [Record(text=text, language=language) for text, language in LANGUAGES]


def sales(seed=13):
    """Synthetic daily shop sales for 2025. Rule: 120 + 0.08 x day of year, +40 at weekends,
    +60 from 1 October to 15 November (festival season), and noise of up to 15 either way."""
    chance = Chance(seed)
    rows = []
    for day in range(365):
        weekday = (day + 2) % 7  # 1 January 2025 was a Wednesday (Monday is 0)
        amount = 120 + 0.08 * day + (40 if weekday >= 5 else 0) + (60 if 273 <= day <= 318 else 0)
        amount += (chance.fraction() - 0.5) * 30
        rows.append(Record(date=_date(day, 2025), sales=round(amount)))
    return rows


def sounds(each=15, seed=17):
    """Synthetic half-second clips at 8,000 samples a second: clap, whistle, hum and silence.

    Each record holds a Sound in "sound" and its kind in "kind". Stage 2: uses math.sin.
    """
    import math

    from ..sounds import Sound

    chance = Chance(seed)
    rate, size = 8000, 4000
    rows = []
    for _ in range(each):
        for kind in ("clap", "whistle", "hum", "silence"):
            samples = []
            start = chance.below(size - 600)
            pitch = 1500 + chance.below(1001) if kind == "whistle" else 100 + chance.below(121)
            height = 3000 + chance.below(3001)
            for i in range(size):
                hiss = (chance.fraction() - 0.5) * 200
                if kind == "clap":
                    if start <= i < start + 400:
                        hiss += (chance.fraction() - 0.5) * 2 * 20000 * math.exp(-(i - start) / 80)
                    value = hiss
                elif kind == "silence":
                    value = hiss
                else:
                    value = height * math.sin(2 * math.pi * pitch * i / rate) + hiss
                samples.append(int(value))
            rows.append(Record(sound=Sound(rate, samples), kind=kind))
    return rows


def clinics(seed=19):
    """Twelve synthetic clinics within about 8 km of central Bhubaneswar (20.2961, 85.8245)."""
    chance = Chance(seed)
    return [
        Record(
            name=f"Clinic {i}",
            lat=round(20.2961 + (chance.fraction() - 0.5) * 0.14, 5),
            lon=round(85.8245 + (chance.fraction() - 0.5) * 0.15, 5),
        )
        for i in range(1, 13)
    ]


def customers(count=200, seed=23):
    """Synthetic customer locations in three neighbourhoods, with monthly orders."""
    chance = Chance(seed)
    centres = [(20.27, 85.80), (20.32, 85.82), (20.29, 85.86)]
    rows = []
    for number in range(1, count + 1):
        lat, lon = chance.pick(centres)
        rows.append(
            Record(
                customer=number,
                lat=round(lat + (chance.fraction() - 0.5) * 0.03, 5),
                lon=round(lon + (chance.fraction() - 0.5) * 0.03, 5),
                orders=1 + chance.below(12),
            )
        )
    return rows


PEOPLE = [
    "Aarav",
    "Aditi",
    "Akash",
    "Ananya",
    "Arjun",
    "Asha",
    "Bhavna",
    "Deepak",
    "Divya",
    "Gaurav",
    "Isha",
    "Kabir",
    "Kavya",
    "Manoj",
    "Meera",
    "Neha",
    "Nikhil",
    "Pooja",
    "Priya",
    "Rahul",
    "Ravi",
    "Riya",
    "Rohan",
    "Sahil",
    "Sanjay",
    "Shreya",
    "Sneha",
    "Sunil",
    "Tanvi",
    "Varun",
]


def friends(seed=29):
    """Synthetic friendships among 30 people in three circles (likely friends inside a circle).

    Returns a list of (person, friend) pairs, for ml.links.
    """
    chance = Chance(seed)
    pairs = []
    for i in range(len(PEOPLE)):
        for j in range(i + 1, len(PEOPLE)):
            same_circle = i % 3 == j % 3
            if chance.fraction() < (0.35 if same_circle else 0.03):
                pairs.append((PEOPLE[i], PEOPLE[j]))
    return pairs


def baskets(count=300, seed=31):
    """Synthetic shopping baskets: lists of items, built from common pairings plus extras."""
    chance = Chance(seed)
    patterns = [
        ["bread", "butter", "milk", "eggs"],
        ["tea", "sugar", "biscuits", "milk"],
        ["rice", "dal", "onion", "oil"],
        ["chips", "cola"],
        ["soap", "shampoo"],
    ]
    extras = ["bananas", "curd", "salt", "tomato", "potato", "coffee", "jam"]
    result = []
    for _ in range(count):
        basket = set()
        for item in chance.pick(patterns):
            if chance.fraction() < 0.8:
                basket.add(item)
        for _ in range(chance.below(3)):
            basket.add(chance.pick(extras))
        if basket:
            result.append(sorted(basket))
    return result


MOVIES = [
    ("Space Run", "action"),
    ("Fast Hearts", "romance"),
    ("Laugh Line", "comedy"),
    ("Last Stand", "action"),
    ("Moonlit Letters", "romance"),
    ("Office Chaos", "comedy"),
    ("Red Signal", "action"),
    ("Monsoon Song", "romance"),
    ("Uncle on Holiday", "comedy"),
    ("Iron Bridge", "action"),
    ("Two Tickets", "romance"),
    ("Wedding Mix-up", "comedy"),
]


def ratings(users=30, seed=37):
    """Synthetic movie ratings from 1 to 5. Each user loves one kind of film and rates about 60% of films."""
    chance = Chance(seed)
    kinds = ["action", "romance", "comedy"]
    rows = []
    for user in range(1, users + 1):
        loves = chance.pick(kinds)
        for title, kind in MOVIES:
            if chance.fraction() < 0.6:
                base = 4.3 if kind == loves else 2.3
                rating = min(5, max(1, round(base + (chance.fraction() - 0.5) * 2)))
                rows.append(Record(user=user, movie=title, kind=kind, rating=rating))
    return rows


def logins(count=400, seed=41):
    """Synthetic logins; about 3% are unusual (night hour, many failed attempts, new device, far away).

    The label column says which are unusual, for checking an outlier model.
    """
    chance = Chance(seed)
    rows = []
    for _ in range(count):
        if chance.fraction() < 0.03:
            rows.append(
                Record(
                    user=1 + chance.below(20),
                    hour=1 + chance.below(4),
                    failed_attempts=3 + chance.below(6),
                    new_device=1,
                    km_from_usual=500 + chance.below(1501),
                    label="unusual",
                )
            )
        else:
            rows.append(
                Record(
                    user=1 + chance.below(20),
                    hour=8 + chance.below(15),
                    failed_attempts=chance.below(2),
                    new_device=1 if chance.fraction() < 0.05 else 0,
                    km_from_usual=chance.below(21),
                    label="usual",
                )
            )
    return rows


# name, hair, feathers, scales, lays eggs, gives milk, lives in water, flies, legs, fins, kind
ANIMALS = """
cow y n n n y n n 4 n mammal
dog y n n n y n n 4 n mammal
cat y n n n y n n 4 n mammal
elephant y n n n y n n 4 n mammal
tiger y n n n y n n 4 n mammal
monkey y n n n y n n 4 n mammal
horse y n n n y n n 4 n mammal
rabbit y n n n y n n 4 n mammal
goat y n n n y n n 4 n mammal
camel y n n n y n n 4 n mammal
squirrel y n n n y n n 4 n mammal
deer y n n n y n n 4 n mammal
mouse y n n n y n n 4 n mammal
bat y n n n y n y 2 n mammal
whale n n n n y y n 0 y mammal
dolphin n n n n y y n 0 y mammal
seal y n n n y y n 0 n mammal
platypus y n n y y y n 4 n mammal
sparrow n y n y n n y 2 n bird
crow n y n y n n y 2 n bird
eagle n y n y n n y 2 n bird
parrot n y n y n n y 2 n bird
pigeon n y n y n n y 2 n bird
peacock n y n y n n y 2 n bird
owl n y n y n n y 2 n bird
duck n y n y n y y 2 n bird
swan n y n y n y y 2 n bird
penguin n y n y n y n 2 n bird
ostrich n y n y n n n 2 n bird
emu n y n y n n n 2 n bird
kiwi n y n y n n n 2 n bird
hen n y n y n n n 2 n bird
rohu n n y y n y n 0 y fish
catfish n n n y n y n 0 y fish
shark n n y y n y n 0 y fish
goldfish n n y y n y n 0 y fish
tuna n n y y n y n 0 y fish
hilsa n n y y n y n 0 y fish
pomfret n n y y n y n 0 y fish
mackerel n n y y n y n 0 y fish
seahorse n n n y n y n 0 y fish
flying-fish n n y y n y y 0 y fish
cobra n n y y n n n 0 n reptile
python n n y y n n n 0 n reptile
lizard n n y y n n n 4 n reptile
gecko n n y y n n n 4 n reptile
chameleon n n y y n n n 4 n reptile
crocodile n n y y n y n 4 n reptile
turtle n n y y n y n 4 n reptile
tortoise n n y y n n n 4 n reptile
"""


def animals():
    """Fifty animal cards with yes/no features, the kind of card set used to teach trees without a computer.

    Columns: name, hair, feathers, scales, lays_eggs, gives_milk, lives_in_water,
    flies, legs, fins, kind (mammal, bird, fish or reptile). The features are
    simplified for a card game: "flies" means it can fly or glide (bats yes,
    hens and penguins no; a flying fish glides), "hair" means hair that you can
    see (whales and dolphins no), "scales" is no for catfish and seahorses.
    The awkward cards (bat, whale, platypus, penguin, flying fish) are the point.
    """
    names = ["hair", "feathers", "scales", "lays_eggs", "gives_milk", "lives_in_water", "flies", "legs", "fins"]
    rows = []
    for line in ANIMALS.strip().splitlines():
        parts = line.split()
        record = Record(name=parts[0])
        for column, value in zip(names, parts[1:10]):
            record[column] = int(value) if column == "legs" else ("yes" if value == "y" else "no")
        record["kind"] = parts[10]
        rows.append(record)
    return rows


def iris():
    """Fisher's iris flowers, 150 records (real data, CC BY 4.0)."""
    from .iris_data import COLUMNS, ROWS

    return [Record(zip(COLUMNS, row)) for row in ROWS]


def digits():
    """1,797 handwritten digits as 8x8 pixels p0..p63 (0 to 16) plus the digit (real data, CC BY 4.0)."""
    from .digits_data import ROWS

    names = [f"p{i}" for i in range(64)] + ["digit"]
    return [Record(zip(names, row)) for row in ROWS]


EXAMPLES = {
    "loans": (loans, "tables", "synthetic loan applications: approve or not"),
    "houses": (houses, "tables", "synthetic house sales with prices and dates"),
    "iris": (iris, "tables", "real: Fisher's iris flowers, 3 kinds"),
    "animals": (animals, "tables", "50 animal cards: mammal, bird, fish or reptile"),
    "fruit": (fruit, "images", "synthetic mango colours: ripe or unripe"),
    "digits": (digits, "images", "real: handwritten digits, 8x8 pixels"),
    "messages": (messages, "text", "synthetic text messages: spam or normal"),
    "languages": (languages, "text", "sentences in English, Hindi and Odia"),
    "sounds": (sounds, "sound", "synthetic clips: clap, whistle, hum, silence"),
    "sales": (sales, "time series", "synthetic daily shop sales for 2025"),
    "clinics": (clinics, "locations", "synthetic clinics in Bhubaneswar"),
    "customers": (customers, "locations", "synthetic customer locations"),
    "friends": (friends, "networks", "synthetic friendships (pairs)"),
    "baskets": (baskets, "networks", "synthetic shopping baskets (lists)"),
    "ratings": (ratings, "ratings", "synthetic movie ratings"),
    "logins": (logins, "logs and events", "synthetic logins, a few unusual"),
}


def example(name):
    """A bundled dataset by name. example("list") describes them all."""
    if name == "list":
        lines = ["Bundled examples: ml.data.example(name)", ""]
        for key, (_, kind, about) in EXAMPLES.items():
            lines.append(f"  {key:<10} {kind:<16} {about}")
        return Shown("\n".join(lines))
    if name not in EXAMPLES:
        raise ValueError(f"there is no example called {name!r}; ml.data.example('list') names them all")
    return EXAMPLES[name][0]()
