import { AnimatePresence, motion } from "motion/react";
import { Scene } from "./scene/Scene";
import { useStore } from "./lib/store";
import { TopBar } from "./ui/TopBar";
import { ManualPanel } from "./ui/ManualPanel";
import { EquationPanel } from "./ui/EquationPanel";
import { ToolCrib } from "./ui/ToolCrib";
import { CameraPip } from "./ui/CameraPip";
import { Nova } from "./ui/Nova";
import { PendingSheet } from "./ui/PendingSheet";
import { Callouts, GrabChip, Pointers } from "./ui/Overlays";
import { ViewDock } from "./ui/ViewDock";
import { GestureGuide } from "./ui/GestureGuide";
import { CalibrationScreen, FaceIdScreen, StartScreen } from "./ui/Screens";
import { GestureTutorial, NewFaceSheet, RecordScreen } from "./ui/Onboarding";
import { TestCanvas } from "./ui/TestCanvas";

export function App() {
  const screen = useStore((s) => s.ui.screen);
  const hudVisible = screen === "main";
  const dimmed = screen !== "main";
  return (
    <div className="app">
      <motion.div className="stage" animate={dimmed ? { filter: "blur(14px) brightness(0.55)", scale: 1.04 }
          // no filter at all once back on the main screen: even "blur(0px)" costs a full-screen pass every frame
          : { filter: "blur(0px) brightness(1)", scale: 1, transitionEnd: { filter: "none" } }}
        transition={{ duration: 0.7, ease: [0.16, 1, 0.3, 1] }}>
        <Scene />
      </motion.div>
      <div className="stage-shade" />

      <AnimatePresence>
        {hudVisible && (
          <motion.div key="hud" className="hud" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            transition={{ duration: 0.45 }}>
            <Callouts />
            <TopBar />
            <motion.aside className="col-left" initial={{ x: -30, opacity: 0 }} animate={{ x: 0, opacity: 1 }}
              transition={{ type: "spring", stiffness: 220, damping: 30, delay: 0.08 }}>
              <ManualPanel />
            </motion.aside>
            <motion.aside className="col-right" initial={{ x: 30, opacity: 0 }} animate={{ x: 0, opacity: 1 }}
              transition={{ type: "spring", stiffness: 220, damping: 30, delay: 0.14 }}>
              <EquationPanel />
              <ToolCrib />
              <CameraPip />
            </motion.aside>
            <ViewDock />
            <GestureGuide />
            <PendingSheet />
            <Nova />
          </motion.div>
        )}
      </AnimatePresence>
      {hudVisible && <Pointers />}
      {hudVisible && <GrabChip />}

      <AnimatePresence mode="wait">
        {screen === "start" && <StartScreen key="start" />}
        {screen === "faceid" && <FaceIdScreen key="faceid" />}
        {screen === "calibrate" && <CalibrationScreen key="calib" />}
        {screen === "onboard" && <GestureTutorial key="onboard" />}
        {screen === "record" && <RecordScreen key="record" />}
        {screen === "test" && <TestCanvas key="test" />}
      </AnimatePresence>
      <NewFaceSheet />
    </div>
  );
}
