"""Draw the application mark at build time."""
from PIL import Image,ImageDraw

icon=Image.new('RGBA',(512,512))
pen=ImageDraw.Draw(icon)
pen.rounded_rectangle((8,8,504,504),radius=115,fill='#103A44')
pen.line([(156,435),(156,320)],width=72,fill='#56E3BD')
pen.arc((120,118,472,482),180,270,fill='#56E3BD',width=72)
pen.polygon([(290,58),(426,154),(290,251)],fill='#FFFFFF')
pen.ellipse((254,359,330,435),fill='#FFFFFF')
icon.save('turn.ico',sizes=[(n,n) for n in (16,24,32,48,64,128,256)])
