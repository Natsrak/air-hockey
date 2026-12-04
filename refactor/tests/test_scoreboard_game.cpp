#include <cassert>
#include "scoreboard_game.h"

using namespace scoreboard;
constexpr PowerBands MEASURED{20, 80, 22, 85}; // Fixture values, not commissioning data.
constexpr uint16_t CLEAR = 180, BLOCKED = 757;

static void startPlaying(Game &game) {
  game.begin(0);
  assert(game.update(1, CLEAR, CLEAR, false, false).button == Button::None);
  assert(game.update(101, CLEAR, CLEAR, false, false).button == Button::Reset);
  assert(game.update(250, CLEAR, CLEAR, true, false).event == Event::None);
  assert(!game.totalsKnown());
  assert(game.update(251, CLEAR, CLEAR, false, false).event == Event::Reset);
  assert(game.totalsKnown() && game.robot == 0 && game.opponent == 0);
}

static void win(bool robotWins) {
  Game game(MEASURED);
  startPlaying(game);
  uint32_t time = 300;
  for (unsigned score = 1; score <= 9; ++score) {
    game.update(time, CLEAR, CLEAR, false, false);
    game.update(time + 200, CLEAR, CLEAR, false, false);
    const uint16_t robot = robotWins ? BLOCKED : CLEAR;
    const uint16_t opponent = robotWins ? CLEAR : BLOCKED;
    assert(game.update(time + 201, robot, opponent, false, false).event == Event::None);
    assert(game.update(time + 204, robot, opponent, false, false).event ==
           (score == 9 ? (robotWins ? Event::WinRobot : Event::WinOpponent)
                       : (robotWins ? Event::GoalRobot : Event::GoalOpponent)));
    assert((robotWins ? game.robot : game.opponent) == score);
    time += 1500;
  }
  const uint32_t wonAt = time - 1500 + 204;
  assert(game.update(wonAt + 1000, BLOCKED, BLOCKED, false, false).event == Event::None);
  assert(game.update(wonAt + 1999, BLOCKED, BLOCKED, false, false).button == Button::None);
  assert(game.update(wonAt + 2000, BLOCKED, BLOCKED, false, false).button == Button::Reset);
  assert(game.totalsKnown());
  assert(game.update(wonAt + 2149, BLOCKED, BLOCKED, true, false).event == Event::None);
  assert((robotWins ? game.robot : game.opponent) == 9);
  assert(game.update(wonAt + 2150, BLOCKED, BLOCKED, false, false).event == Event::Reset);
  assert(game.robot == 0 && game.opponent == 0);
  assert(game.update(wonAt + 3000, BLOCKED, BLOCKED, false, false).event == Event::None);
}

int main() {
  const PowerBands highStandby{3000, 1300, 3000, 1300};
  assert(highStandby.calibrated());
  assert(highStandby.classify(4010, 4010) == Power::Off);
  assert(highStandby.classify(846, 234) == Power::On);
  assert(highStandby.classify(4010, 234) == Power::Unknown);
  assert(highStandby.classify(2000, 234) == Power::Unknown);

  Game uncalibrated({-1, -1, -1, -1});
  uncalibrated.begin(0);
  assert(uncalibrated.update(6000, 0, 0, false, false).button == Button::None);
  assert(uncalibrated.state == State::Uncalibrated);

  Game ambiguous(MEASURED);
  ambiguous.begin(0);
  assert(ambiguous.update(100, 10, CLEAR, false, false).button == Button::None);
  assert(ambiguous.update(8000, 10, CLEAR, false, false).event == Event::PowerUnknown);
  assert(ambiguous.update(8100, 0, 0, false, false).button == Button::None);
  assert(ambiguous.update(8200, 0, 0, false, false).button == Button::None);

  Game cold(MEASURED);
  cold.begin(0);
  assert(cold.update(0, 15, 15, false, false).button == Button::None);
  assert(cold.update(99, 15, 15, false, false).button == Button::None);
  assert(cold.update(100, 15, 15, false, false).button == Button::Power);
  assert(cold.update(249, CLEAR, BLOCKED, true, false).button == Button::None);
  assert(cold.update(250, CLEAR, BLOCKED, false, false).button == Button::None);
  assert(cold.update(251, 15, 15, false, false).button == Button::None);
  assert(cold.update(351, 15, 15, false, false).button == Button::None);
  assert(cold.update(352, CLEAR, BLOCKED, false, false).button == Button::None);
  assert(cold.update(451, CLEAR, BLOCKED, false, false).button == Button::None);
  assert(cold.update(452, CLEAR, BLOCKED, false, false).button == Button::Reset);
  assert(cold.update(602, CLEAR, BLOCKED, false, false).event == Event::Reset);

  Game resetSettles(highStandby);
  resetSettles.begin(0);
  resetSettles.update(1, CLEAR, CLEAR, false, false);
  assert(resetSettles.update(101, CLEAR, CLEAR, false, false).button == Button::Reset);
  resetSettles.update(120, 4010, 4010, true, false);
  assert(resetSettles.update(251, 4010, 4010, false, false).event == Event::None);
  assert(!resetSettles.totalsKnown());
  resetSettles.update(300, CLEAR, CLEAR, false, false);
  assert(resetSettles.update(399, CLEAR, CLEAR, false, false).event == Event::None);
  assert(resetSettles.update(400, CLEAR, CLEAR, false, false).event == Event::Reset);

  Game manual(MEASURED);
  startPlaying(manual);
  manual.update(300, CLEAR, CLEAR, false, false);
  manual.update(500, CLEAR, CLEAR, false, false);
  manual.update(501, BLOCKED, CLEAR, false, false);
  assert(manual.update(504, BLOCKED, CLEAR, false, false).event == Event::GoalRobot);
  auto reset = manual.update(540, BLOCKED, CLEAR, false, true);
  assert(reset.event == Event::Reset && reset.button == Button::None);
  assert(manual.robot == 0 && manual.opponent == 0);
  assert(manual.update(700, BLOCKED, CLEAR, false, false).event == Event::None);

  win(true);
  win(false);
}
