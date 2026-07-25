import streamlit as st
from streamlit_molstar import st_molstar, st_molstar_rcsb, st_molstar_remote
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run Molstar with a PDB file.")
    parser.add_argument('pdb_file', type=str, help='PDB file name')
    args = parser.parse_args()

    st_molstar(args.pdb_file, key='3')

if __name__ == "__main__":
    main()


# import streamlit as st
# from streamlit.components.v1 import html

# video_html = """
# <video id="videoElement" controls>
#   <source src="YOUR_VIDEO_URL" type="video/mp4">
#   Your browser does not support the video tag.
# </video>
# <button onclick="startPiP()">Start Picture-in-Picture</button>

# <script>
# async function startPiP() {
#   const videoElement = document.getElementById('videoElement');
#   try {
#     if (videoElement !== document.pictureInPictureElement)
#       await videoElement.requestPictureInPicture();
#     else
#       await document.exitPictureInPicture();
#   } catch (error) {
#     console.error(error);
#   }
# }
# </script>
# """

# st.components.v1.html(video_html, height=300)