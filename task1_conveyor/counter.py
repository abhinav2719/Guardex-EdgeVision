class Counter:
    def __init__(self, line, cfg):
        self.line, self.cfg = line,cfg
        self.total = 0
        self.previous = {}
        self.counted = set()

    def update(self, tracks, index, timestamp):
        live = {t.id for t in tracks}
        self.counted.intersection_update(live)
        self.previous = {i:x for i,x in self.previous.items() if i in live}
        events = []
        for track in tracks:
            if track.state == "lost" or track.id in self.counted:
                continue
            x = (track.position[0]-self.line)*self.cfg.direction
            if x <= -self.cfg.band_m and x < 0:
                self.previous[track.id] = x
            elif (track.state == "confirmed" and self.previous.get(track.id,0) < 0
                  and x >= self.cfg.band_m):
                self.counted.add(track.id)
                self.total += 1
                events.append(dict(track_id=track.id, frame_index=index, timestamp_s=timestamp))
        return events

