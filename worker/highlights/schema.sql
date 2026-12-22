-- One row per reader per highlighted passage. uid is a random id made in the reader's browser,
-- used only to count each reader once; day is the day number (no time of day, no IP, no user agent).
CREATE TABLE IF NOT EXISTS hl (
  page TEXT NOT NULL,
  uid  TEXT NOT NULL,
  s    INTEGER NOT NULL,
  e    INTEGER NOT NULL,
  q    TEXT NOT NULL,
  p    TEXT NOT NULL,
  x    TEXT NOT NULL,
  day  INTEGER NOT NULL,
  PRIMARY KEY (page, uid, s, e)
);
CREATE INDEX IF NOT EXISTS hl_uid_day ON hl (uid, day);
