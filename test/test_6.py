class TweetCounts:

    def __init__(self):
        self.tweets = {}

    def recordTweet(self, tweetName: str, time: int) -> None:
        if tweetName in self.tweets.keys():
            self.tweets[tweetName].append(time)
        else:
            self.tweets[tweetName] = [time]

    def getTweetCountsPerFrequency(self, freq: str, tweetName: str, startTime: int, endTime: int) -> list[int]:
        timings = self.tweets[tweetName]
        if freq == "minute":
            base = 59
        elif freq == "hour":
            base = 3599
        elif freq == "day":
            base = 86399

        if (endTime - startTime) % base != 0:
            x = 1
        else:
            x = 0
        slots = (endTime - startTime) // base + x

        output = [0] * slots
        for time in timings:
            if (time < startTime) or (time > endTime):
                continue
            index = ((time - startTime) // base) % base
            output[index] += 1

        excluded = []
        for i in range(slots - 1, 0, -1):
            if output[i] == 1:
                break
            if output[i] == 0:
                excluded.append(i)


        return [output[i] for i in range(slots) if i not in excluded]

# Your TweetCounts object will be instantiated and called as such:
# obj = TweetCounts()
# obj.recordTweet(tweetName,time)
# param_2 = obj.getTweetCountsPerFrequency(freq,tweetName,startTime,endTime)


# =====================================================================
# TEST SUITE
# =====================================================================
# Expected behaviour (LeetCode 1348 "Tweet Counts Per Frequency"):
# - freq "minute" / "hour" / "day" -> chunk size 60 / 3600 / 86400 seconds.
# - Chunks start at startTime, NOT at a round clock time:
#       [startTime, startTime + size - 1], [startTime + size, startTime + 2*size - 1], ...
#   The last chunk is cut short at endTime.
# - startTime and endTime are both inclusive.
# - Number of chunks = (endTime - startTime) // size + 1.
# - Return one count per chunk, INCLUDING chunks with 0 tweets.


def _make(records):
    tc = TweetCounts()
    for name, time in records:
        tc.recordTweet(name, time)
    return tc


def _check(label, got, expected):
    assert got == expected, f"{label}: expected {expected}, got {got}"


def uc1_problem_example():
    """UC1  example from the problem statement"""
    tc = _make([("tweet3", 0), ("tweet3", 60), ("tweet3", 10)])
    _check("minute [0, 59]", tc.getTweetCountsPerFrequency("minute", "tweet3", 0, 59), [2])
    _check("minute [0, 60]", tc.getTweetCountsPerFrequency("minute", "tweet3", 0, 60), [2, 1])
    tc.recordTweet("tweet3", 120)
    _check("hour [0, 210]", tc.getTweetCountsPerFrequency("hour", "tweet3", 0, 210), [4])


def uc2_empty_chunks_are_kept():
    """UC2  chunks with 0 tweets are returned as 0, not dropped"""
    tc = _make([("t", 0), ("t", 130)])
    # chunks: [0, 59] [60, 119] [120, 179]
    _check("minute [0, 179]", tc.getTweetCountsPerFrequency("minute", "t", 0, 179), [1, 0, 1])


def uc3_chunks_aligned_to_start_time():
    """UC3  chunks start at startTime, not at a round minute"""
    tc = _make([("t", 30), ("t", 89), ("t", 90)])
    # chunks: [30, 89] [90, 149]
    _check("minute [30, 149]", tc.getTweetCountsPerFrequency("minute", "t", 30, 149), [2, 1])


def uc4_inclusive_bounds_and_out_of_range():
    """UC4  startTime/endTime inclusive, tweets outside the range ignored"""
    tc = _make([("t", 9), ("t", 10), ("t", 70), ("t", 71)])
    # chunks: [10, 69] [70, 70]  (last chunk cut at endTime); 9 and 71 are outside
    _check("minute [10, 70]", tc.getTweetCountsPerFrequency("minute", "t", 10, 70), [1, 1])


def uc5_single_point_range():
    """UC5  startTime == endTime gives exactly one chunk"""
    tc = _make([("t", 5)])
    _check("minute [5, 5]", tc.getTweetCountsPerFrequency("minute", "t", 5, 5), [1])
    _check("minute [6, 6]", tc.getTweetCountsPerFrequency("minute", "t", 6, 6), [0])


def uc6_hour_frequency():
    """UC6  hour chunks are 3600 seconds"""
    tc = _make([("t", 0), ("t", 3599), ("t", 3600), ("t", 7200)])
    # chunks: [0, 3599] [3600, 7199] [7200, 7200]
    _check("hour [0, 7200]", tc.getTweetCountsPerFrequency("hour", "t", 0, 7200), [2, 1, 1])


def uc7_day_frequency():
    """UC7  day chunks are 86400 seconds (one chunk even across t=86400)"""
    tc = _make([("t", 79999), ("t", 80000), ("t", 86399), ("t", 86400), ("t", 90000), ("t", 90001)])
    # one chunk: [80000, 90000]; 79999 and 90001 are outside
    _check("day [80000, 90000]", tc.getTweetCountsPerFrequency("day", "t", 80000, 90000), [4])


def uc8_tweet_names_are_isolated():
    """UC8  counts for one tweet name don't include other names"""
    tc = _make([("a", 10), ("b", 10), ("b", 20)])
    _check("a minute [0, 59]", tc.getTweetCountsPerFrequency("minute", "a", 0, 59), [1])
    _check("b minute [0, 59]", tc.getTweetCountsPerFrequency("minute", "b", 0, 59), [2])


def uc9_duplicate_timestamps():
    """UC9  several tweets at the same second are all counted"""
    tc = _make([("t", 5), ("t", 5), ("t", 5)])
    _check("minute [0, 59]", tc.getTweetCountsPerFrequency("minute", "t", 0, 59), [3])


def uc10_records_out_of_order():
    """UC10 tweets recorded in non-chronological order"""
    tc = _make([("t", 120), ("t", 0), ("t", 60)])
    _check("minute [0, 179]", tc.getTweetCountsPerFrequency("minute", "t", 0, 179), [1, 1, 1])


def uc11_unknown_tweet_name():
    """UC11 a name that was never recorded gives all-zero chunks"""
    tc = _make([("t", 0)])
    _check("ghost minute [0, 119]", tc.getTweetCountsPerFrequency("minute", "ghost", 0, 119), [0, 0])


def uc12_large_timestamps():
    """UC12 timestamps near the 10^9 upper bound"""
    tc = _make([("t", 999_999_999), ("t", 1_000_000_000)])
    # chunks: [999_999_940, 999_999_999] [1_000_000_000, 1_000_000_000]
    got = tc.getTweetCountsPerFrequency("minute", "t", 999_999_940, 1_000_000_000)
    _check("minute [999_999_940, 1e9]", got, [1, 1])


def uc13_freq_built_at_runtime():
    """UC13 freq string built at runtime (e.g. read from input)"""
    tc = _make([("t", 0)])
    freq = "".join(["min", "ute"])  # equal to "minute" but a different object
    _check("minute [0, 59]", tc.getTweetCountsPerFrequency(freq, "t", 0, 59), [1])


def run_tests() -> None:
    use_cases = [
        uc1_problem_example,
        uc2_empty_chunks_are_kept,
        uc3_chunks_aligned_to_start_time,
        uc4_inclusive_bounds_and_out_of_range,
        uc5_single_point_range,
        uc6_hour_frequency,
        uc7_day_frequency,
        uc8_tweet_names_are_isolated,
        uc9_duplicate_timestamps,
        uc10_records_out_of_order,
        uc11_unknown_tweet_name,
        uc12_large_timestamps,
        uc13_freq_built_at_runtime,
    ]
    for use_case in use_cases:
        use_case()
        print(f"PASS  {use_case.__doc__}")



if __name__ == "__main__":
    run_tests()