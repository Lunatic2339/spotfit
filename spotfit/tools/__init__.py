"""External tools: Kakao Local, MOLIT rent transactions, ODsay transit.

Every call goes through tools.cache.fetch(), which returns (payload, source, error)
where source is one of: live | cache | synthetic.
"""
