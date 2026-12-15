"""Sort Polymarket questions into categories by keyword."""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Polymarket question-text classifier
# Order matters: more specific patterns first, then broader catch-alls.
# Each tuple: (compiled_regex, group)
# ---------------------------------------------------------------------------
_CATEGORY_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Sports — specific leagues/events first
    (re.compile(r"\b(NFL|Super Bowl|AFC|NFC|touchdown|quarterback|NFL Draft)\b", re.I), "Sports"),
    (re.compile(r"\b(NBA|Lakers|Celtics|Warriors|76ers|Bucks|basketball|dunk contest)\b", re.I), "Sports"),
    (re.compile(r"\b(MLB|World Series|home run|baseball|pitcher|batting)\b", re.I), "Sports"),
    (re.compile(r"\b(NHL|Stanley Cup|hockey|puck)\b", re.I), "Sports"),
    (re.compile(r"\b(NCAA|March Madness|Heisman|college football|college basketball)\b", re.I), "Sports"),
    (re.compile(r"\b(UFC|MMA|boxing|fight night|knockout|bout)\b", re.I), "Sports"),
    (re.compile(r"\b(Premier League|Champions League|La Liga|Serie A|Bundesliga|Europa League|soccer|football match|EPL|MLS)\b", re.I), "Sports"),
    (re.compile(r"\b(Formula 1|F1|Grand Prix|NASCAR|IndyCar|Le Mans)\b", re.I), "Sports"),
    (re.compile(r"\b(PGA|Masters|golf|Open Championship|Ryder Cup)\b", re.I), "Sports"),
    (re.compile(r"\b(ATP|WTA|tennis|Wimbledon|US Open tennis|French Open|Australian Open)\b", re.I), "Sports"),
    (re.compile(r"\b(WNBA|women's basketball)\b", re.I), "Sports"),
    (re.compile(r"\bwin (Game|Round|Match|Set)\b", re.I), "Sports"),
    (re.compile(r"\b(spread|moneyline|over/under|total points|total goals)\b", re.I), "Sports"),

    # Esports
    (re.compile(r"\b(League of Legends|LoL|CS:?GO|CS2|Dota 2|Valorant|esports?|e-sports?)\b", re.I), "Esports"),

    # Crypto — specific coins and crypto terms
    (re.compile(r"\b(Bitcoin|BTC|Ethereum|ETH|Solana|SOL|Dogecoin|DOGE|XRP|Shiba|crypto|blockchain|DeFi|NFT|altcoin|memecoin)\b", re.I), "Crypto"),

    # Finance — markets, fed, economic data
    (re.compile(r"\b(S&P 500|SPX|Nasdaq|Dow Jones|stock market|DJIA|Russell 2000)\b", re.I), "Finance"),
    (re.compile(r"\b(Federal Reserve|Fed |interest rate|rate cut|rate hike|FOMC|Powell|monetary policy)\b", re.I), "Finance"),
    (re.compile(r"\b(CPI|inflation|GDP|unemployment rate|payrolls|jobs report|PCE|PPI)\b", re.I), "Finance"),
    (re.compile(r"\b(tariff|trade war|import duty|trade deal|trade agreement)\b", re.I), "Finance"),
    (re.compile(r"\b(Treasury|bond yield|T-note|debt ceiling|government shutdown)\b", re.I), "Finance"),
    (re.compile(r"\b(IPO|earnings|revenue|stock price|market cap|share price)\b", re.I), "Finance"),
    (re.compile(r"\b(oil price|gold price|WTI|Brent|crude|gas price|commodity)\b", re.I), "Finance"),
    (re.compile(r"\b(EUR/USD|USD/JPY|forex|exchange rate|dollar index)\b", re.I), "Finance"),
    (re.compile(r"\b(recession|GDP growth|economic)\b", re.I), "Finance"),

    # Politics — elections, government
    (re.compile(r"\b(president|presidential|election|vote|ballot|primary|caucus|nominee|candidate|inauguration)\b", re.I), "Politics"),
    (re.compile(r"\b(Senate|Congress|House of Representatives|speaker|majority leader|filibuster)\b", re.I), "Politics"),
    (re.compile(r"\b(Trump|Biden|Harris|DeSantis|Vance|Pence|MAGA|Democrat|Republican|GOP)\b", re.I), "Politics"),
    (re.compile(r"\b(governor|mayor|cabinet|Supreme Court|SCOTUS|executive order|impeach)\b", re.I), "Politics"),
    (re.compile(r"\b(poll|approval rating|538|RealClearPolitics|electoral college|swing state)\b", re.I), "Politics"),
    (re.compile(r"\b(legislation|bill pass|signed into law|veto)\b", re.I), "Politics"),

    # Weather
    (re.compile(r"\b(temperature|high temp|low temp|degrees|Fahrenheit|Celsius|heat wave|cold snap)\b", re.I), "Weather"),
    (re.compile(r"\b(rain|snow|precipitation|hurricane|tornado|tropical storm|flood|drought|wildfire)\b", re.I), "Weather"),
    (re.compile(r"\b(weather|forecast|climate|arctic ice|sea level)\b", re.I), "Weather"),

    # Entertainment
    (re.compile(r"\b(Oscar|Academy Award|Grammy|Emmy|Golden Globe|BAFTA|SAG Award|Tony Award)\b", re.I), "Entertainment"),
    (re.compile(r"\b(Spotify|Billboard|iTunes|streaming|album sales|chart|number one hit)\b", re.I), "Entertainment"),
    (re.compile(r"\b(Rotten Tomatoes|box office|movie|film|sequel|Marvel|Disney|Netflix|HBO)\b", re.I), "Entertainment"),
    (re.compile(r"\b(TV show|series|season finale|premiere|ratings|viewership)\b", re.I), "Entertainment"),
    (re.compile(r"\b(Taylor Swift|Drake|Beyoncé|Kanye|celebrity|influencer|MrBeast|YouTube)\b", re.I), "Entertainment"),
    (re.compile(r"\b(video game|GTA|PlayStation|Xbox|Nintendo|Steam|Twitch)\b", re.I), "Entertainment"),
    (re.compile(r"\b(Super Bowl halftime|concert|tour|festival|SNL)\b", re.I), "Entertainment"),

    # World Events
    (re.compile(r"\b(war|ceasefire|peace|military|invasion|troops|NATO|UN Security|sanctions|conflict)\b", re.I), "World Events"),
    (re.compile(r"\b(Ukraine|Russia|China|Taiwan|Israel|Gaza|Iran|North Korea|Syria)\b", re.I), "World Events"),
    (re.compile(r"\b(Pope|Vatican|Nobel Prize|Epstein|extradition|asylum)\b", re.I), "World Events"),
    (re.compile(r"\b(Greenland|annex|sovereignty|territory)\b", re.I), "World Events"),

    # Science/Tech
    (re.compile(r"\b(AI|artificial intelligence|GPT|LLM|ChatGPT|Claude|machine learning|AGI)\b", re.I), "Science/Tech"),
    (re.compile(r"\b(SpaceX|Starship|NASA|Mars|Moon|rocket|launch|orbit|satellite)\b", re.I), "Science/Tech"),
    (re.compile(r"\b(Apple|iPhone|Google|Meta|Microsoft|Tesla|autonomous|self-driving|Waymo)\b", re.I), "Science/Tech"),

    # Media (mentions, search trends, headlines)
    (re.compile(r"\b(mention|headline|Google search|trending|viral|tweet|post)\b", re.I), "Media"),
]


def classify_question(question: str) -> str:
    """Classify a Polymarket question into a category group.

    Returns the first matching category, or 'Other' if no match.
    """
    if not question:
        return "Other"
    for pattern, group in _CATEGORY_PATTERNS:
        if pattern.search(question):
            return group
    return "Other"
