import cv2
import numpy as np
import os

# ---------- 參數與初始設定 ----------
video_path = "traffic.mp4"  # 預期的輸入影片檔名（相對路徑）
cap = cv2.VideoCapture(video_path)

# 簡單的檔案與裝置檢查（方便除錯）
print("Working directory:", os.getcwd())
print("Video absolute path:", os.path.abspath(video_path))
print("Video exists:", os.path.exists(video_path))
print("cap.isOpened():", cap.isOpened())

# 畫面顯示相關變數
mode = 0           # 顯示模式（0: 原圖, 1~9: 各種處理, 10: demo 偵測）
prev_gray = None   # 儲存上一張灰階影格，用於前後幀差分
last_mode = 0      # 紀錄上一次模式，便於模式切換時做初始化

winname = "Smart Video Processing System"
cv2.namedWindow(winname, cv2.WINDOW_NORMAL)
try:
    cv2.setWindowProperty(winname, cv2.WND_PROP_TOPMOST, 1)
except Exception:

    pass


while True:
    # 讀取一影格
    ret, frame = cap.read()
    if not ret:
        print("影片結束")
        break

    h, w = frame.shape[:2]
    
    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 當從其他模式切換到 mode 10 時，初始化 prev_gray
    if mode == 10 and last_mode != 10:
        prev_gray = gray_full.copy()
    last_mode = mode

    # =========================
    # Mode 1~8: 基礎影像處理範例
    # - 這些模式用來示範常見濾波、邊緣偵測、顏色空間轉換與形態學。
    # =========================
    if mode == 1:
        # 灰階輸出）
        show = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    elif mode == 2:
        # 高斯模糊（去雜訊）
        show = cv2.GaussianBlur(frame, (15, 15), 0)

    elif mode == 3:
        # Canny 邊緣偵測
        show = cv2.Canny(frame, 100, 200)

    elif mode == 4:
        # 自適應閾值（適合光照不均的場景）
        show = cv2.adaptiveThreshold(
            gray_full,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

    elif mode == 5:
        # 轉 HSV
        show = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    elif mode == 6:
        # 侵蝕，會縮小亮區，常用於去除小雜訊
        kernel = np.ones((5, 5), np.uint8)
        show = cv2.erode(frame, kernel, iterations=1)

    elif mode == 7:
        # 膨脹，會擴大亮區，常用於連接斷裂的區塊
        kernel = np.ones((5, 5), np.uint8)
        show = cv2.dilate(frame, kernel, iterations=1)

    elif mode == 8:
        # 找輪廓並繪製（先用邊緣偵測再找輪廓）
        edges = cv2.Canny(gray_full, 50, 150)
        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )
        show = frame.copy()
        cv2.drawContours(show, contours, -1, (0, 255, 0), 2)

   
    # Mode 9: Bird's-Eye View（透視變換示例）
    # - 範例：把道路的梯形區域投影成俯視圖，方便進行車道分析
  
    elif mode == 9:
        src_points = np.float32([
            [int(w * 0.42), int(h * 0.55)],
            [int(w * 0.58), int(h * 0.55)],
            [int(w * 0.85), int(h * 0.95)],
            [int(w * 0.15), int(h * 0.95)]
        ])

        dst_points = np.float32([
            [int(w * 0.25), 0],
            [int(w * 0.75), 0],
            [int(w * 0.75), h],
            [int(w * 0.25), h]
        ])

        # 計算透視矩陣並執行 warp
        M = cv2.getPerspectiveTransform(src_points, dst_points)
        warped = cv2.warpPerspective(frame, M, (w, h))

        # 在俯視圖上做邊緣偵測並以綠色標示
        gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        edges_warped = cv2.Canny(gray_warped, 50, 150)
        show = warped.copy()
        show[edges_warped > 0] = [0, 255, 0]

        # 顯示原圖上的梯形區域供比對
        frame_indicator = frame.copy()
        cv2.polylines(frame_indicator, [np.int32(src_points)], True, (0, 0, 255), 3)

        # 並排原圖與俯視圖
        show = cv2.hconcat([frame_indicator, show])
        show = cv2.resize(show, (w, h))

        cv2.putText(show, "Bird's-Eye View Lane Mapping", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    
    # Mode 10:
    # =========================
    elif mode == 10:
        show = frame.copy()
        try:
            if prev_gray is None:
                # 若尚未有上一影格，先存下來（第一次執行時會執行）
                prev_gray = gray_full.copy()
            else:
                # 1) 前後幀差分：反映物體移動（簡單且實務常用）
                diff = cv2.absdiff(prev_gray, gray_full)
                _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)

                # 2) 產生梯形 ROI 掩碼，確保只偵測道路內的動態
                roi_polygon = np.array([
                    [int(w * 0.42), int(h * 0.55)],
                    [int(w * 0.58), int(h * 0.55)],
                    [int(w * 0.88), int(h * 0.95)],
                    [int(w * 0.12), int(h * 0.95)]
                ], dtype=np.int32)
                invisible_mask = np.zeros_like(thresh)
                cv2.fillPoly(invisible_mask, [roi_polygon], 255)
                thresh = cv2.bitwise_and(thresh, invisible_mask)

                # 3) 形態學處理：膨脹與閉運算，連接斷裂並去除小雜訊
                kernel = np.ones((5, 5), np.uint8)
                thresh = cv2.dilate(thresh, kernel, iterations=2)
                kernel_close = np.ones((15, 15), np.uint8)
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)

                # 4) 找輪廓並以面積篩選（避免小動物或影像抖動誤判）
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                count = 0
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area < 1000:
                        continue
                    x, y, w_box, h_box = cv2.boundingRect(contour)
                    if w_box < 25 or h_box < 25:
                        continue
                    # 繪製綠色方框表示偵測到的車輛
                    cv2.rectangle(show, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                    count += 1

                # 顯示偵測到的車輛數量（簡報常用的數字化輸出）
                cv2.putText(show, f"Vehicles: {count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        except Exception as e:
            # 保護性錯誤處理：避免單幀錯誤導致程式中斷
            print(f"Mode 10 運算防護中: {e}")

   
    # Mode 0（預設）：直接顯示原圖
  
    else:
        show = frame

    # 每影格結束時更新 prev_gray（為下一張影格做準備）
    prev_gray = gray_full.copy()

    # 若顯示影像是單通道（灰階），轉回 BGR 才能使用 putText 與 imshow
    if len(show.shape) == 2:
        show = cv2.cvtColor(show, cv2.COLOR_GRAY2BGR)

    # 右上角標示目前模式（方便 demo 切換時觀察）
    cv2.putText(show, f"Mode: {mode}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow(winname, show)

   
    # 鍵盤控制
    # - 按鍵 '1'~'9' 對應不同模式，'0' 對應 Mode 10
    # - 'q' 或 ESC 離開
  
    key = cv2.waitKey(30) & 0xFF
    if key == ord('1'):
        mode = 1
    elif key == ord('2'):
        mode = 2
    elif key == ord('3'):
        mode = 3
    elif key == ord('4'):
        mode = 4
    elif key == ord('5'):
        mode = 5
    elif key == ord('6'):
        mode = 6
    elif key == ord('7'):
        mode = 7
    elif key == ord('8'):
        mode = 8
    elif key == ord('9'):
        mode = 9
    elif key == ord('0'):
        mode = 10

    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()